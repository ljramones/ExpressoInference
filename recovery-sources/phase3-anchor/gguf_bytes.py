#!/usr/bin/env python3
"""Per-token DRAM bytes of a GGUF's plain decode step, from its header alone.

Prints the model's metadata (arrays elided), a tensor-type histogram, and the byte classes the
bandwidth floor uses: all weights, the token-embedding table (one row read per token), the
multi-token-prediction block if present (unused by plain decode), and the attention/recurrent
geometry needed for KV and state bytes. Uses llama.cpp's gguf-py from the pinned b12977 tree.

Usage: python3 -I gguf_bytes.py MODEL.gguf [--json OUT.json]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

GGUF_PY = Path.home() / ".cache/expresso-oracle/llama.cpp-1579b0254527/src/gguf-py"
sys.path.insert(0, str(GGUF_PY))
from gguf import GGUFReader  # noqa: E402


def field_value(field):
    parts = field.parts
    if not field.types:
        return None
    t = field.types[0].name
    if t == "ARRAY":
        return f"<array len={len(field.data)}>"
    if t == "STRING":
        return bytes(parts[field.data[0]]).decode("utf-8", "replace")
    return parts[field.data[0]].tolist()[0] if len(parts[field.data[0]]) == 1 else parts[field.data[0]].tolist()


def main():
    path = Path(sys.argv[1])
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    reader = GGUFReader(path)
    meta = {}
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name.startswith("tokenizer.ggml.") and field.types[0].name == "ARRAY":
            continue
        meta[name] = field_value(field)
    for k in sorted(meta):
        v = meta[k]
        if isinstance(v, str) and len(v) > 120:
            v = v[:117] + "..."
        print(f"{k} = {v}")
    by_type = Counter()
    bytes_by_type = Counter()
    groups = defaultdict(int)
    total = 0
    embd = 0
    mtp = 0
    arch = meta["general.architecture"]
    nextn = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    blocks = int(meta[f"{arch}.block_count"])
    first_mtp_block = blocks - nextn
    for t in reader.tensors:
        n = int(t.n_bytes)
        total += n
        by_type[t.tensor_type.name] += 1
        bytes_by_type[t.tensor_type.name] += n
        role = t.name.split(".", 2)[-1] if t.name.startswith("blk.") else t.name
        groups[role] += n
        if t.name == "token_embd.weight":
            embd = n
        if nextn and t.name.startswith("blk.") and int(t.name.split(".")[1]) >= first_mtp_block:
            mtp += n
    print("\n# tensor types (count, bytes)")
    for k, c in sorted(by_type.items()):
        print(f"  {k:8s} {c:5d} {bytes_by_type[k]:>14,d}")
    print("\n# bytes by role (summed over blocks)")
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {k:40s} {v:>14,d}")
    embd_shape = [t for t in reader.tensors if t.name == "token_embd.weight"][0]
    vocab = int(embd_shape.shape[1]) if len(embd_shape.shape) > 1 else None
    summary = {
        "file": str(path),
        "file_bytes": path.stat().st_size,
        "architecture": arch,
        "tensor_bytes_total": total,
        "token_embd_bytes": embd,
        "token_embd_row_bytes": embd // vocab if vocab else None,
        "vocab": vocab,
        "mtp_block_bytes": mtp,
        "nextn_predict_layers": nextn,
        "metadata": {k: v for k, v in meta.items() if not k.startswith("tokenizer.chat_template")},
    }
    print("\n# summary")
    for k in ("file_bytes", "tensor_bytes_total", "token_embd_bytes", "token_embd_row_bytes", "vocab",
              "mtp_block_bytes", "nextn_predict_layers"):
        print(f"  {k} = {summary[k]}")
    if out:
        Path(out).write_text(json.dumps(summary, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
