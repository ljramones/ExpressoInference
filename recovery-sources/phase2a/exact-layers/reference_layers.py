"""Exact-tier layer comparison, reference side (2026-12-12, scratch): the precision-matched v2 reference as
diagnose_quantized_precision.py builds it (decoded GGUF embeddings, Q4_0 projections through the v2 twin with FP16
inputs, FP16 Q/K/V into eager attention), with forward hooks dumping the last row of the residual stream before block 0,
after every block and after the final norm, for the first forward calls of the 512-token case.

Run from NNJava's tools/pretrained with the pinned reference environment:
  python reference_layers.py OUT MODEL_DIR
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
out, model_dir = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from transformers.models.llama import modeling_llama
import generate_gguf_fixture as fixture
from diagnose_quantized_precision import rounded_attention
from fetch_smollm2 import verify
from reference_environment import validate_versions

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
manifest = verify(model_dir)
versions = validate_versions()
model = LlamaForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float32,
                                         attn_implementation="eager").cpu().eval()
state = {"tag": None, "last": None, "done": set()}


def dump(name, tensor):
    if state["tag"]:
        row = tensor[0, -1, :].detach().float().contiguous().numpy().astype("<f4")
        row.tofile(out / f"{state['tag']}-{name}.f32")


def before_first(module, args, kwargs):
    hidden = args[0] if args else kwargs["hidden_states"]
    rows = hidden.shape[1]
    tag = "prefill" if rows == 512 else "decode1" if state["last"] == "prefill" else None
    state["tag"] = tag if tag and tag not in state["done"] else None
    state["last"] = "prefill" if rows == 512 else "other"
    with (out / "calls.txt").open("a") as f:
        f.write(f"rows={tuple(hidden.shape)} tag={state['tag']}\n")
    dump("embed", hidden)


layers = model.model.layers
layers[0].register_forward_pre_hook(before_first, with_kwargs=True)
for i, layer in enumerate(layers):
    layer.register_forward_hook(lambda m, a, o, i=i: dump(f"layer-{i}", o[0] if isinstance(o, tuple) else o))


def after_norm(module, args, output):
    dump("final-norm", output)
    if state["tag"]:
        state["done"].add(state["tag"])


model.model.norm.register_forward_hook(after_norm)
attention = modeling_llama.eager_attention_forward
modeling_llama.eager_attention_forward = rounded_attention(attention, "fp16-qkv")
try:
    fixture.export(model, out / "export", "q4", versions, np, torch, Tokenizer.from_file(str(model_dir / "tokenizer.json")),
                   manifest, [512], 2)
finally:
    modeling_llama.eager_attention_forward = attention
print("reference layer dumps:", len(list(out.glob("*.f32"))))
