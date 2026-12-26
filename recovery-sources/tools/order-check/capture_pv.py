"""Capture real p·V operands from NNJava's SmolLM2-135M Q4_0 workload (fixture fp32-attention) as a GEMM operand set.

The FP64 reference (split-work/evidence/27-phase1/nnjava-fp64/fp64_reference.py) runs the 512 + 40-token trajectory;
for every layer, query head and decode position 512..550 (the fixed path's m = 1 decode products, 513..551 keys) it
records the softmax row p and the head's V, rounded to FP32. Usage: python capture_pv.py FIXTURE_DIR REFERENCE_DIR OUT.gos
"""
import json, struct, sys
from pathlib import Path
import numpy as np, torch

fixture, refdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(refdir))
import fp64_reference as ref

doc = json.loads((fixture / 'benchmark-reference.json').read_text())
case = doc['cases'][0]
meta, weights = ref.read_gguf(fixture / 'model.gguf')
ids = case['ids'] + case['generated_ids'][:-1]
first = len(case['ids'])                      # first decode position
groups = []                                   # (B [kmax, n] float32, [(A [1, k] float32)])

def capture(layer, a, v):                     # a [H, S, S], v [H, S, HD] (KV heads already repeated)
    for h in range(a.shape[0]):
        B = v[h].float().numpy()
        groups.append((B, [a[h, t:t + 1, :t + 1].float().numpy() for t in range(first, a.shape[1])]))

with torch.inference_mode():
    ref.forward(meta, weights, ids, torch.float64, capture)
with out.open('wb') as f:
    f.write(b'GOS1' + struct.pack('<i', len(groups)))
    for B, products in groups:
        f.write(struct.pack('<iii', B.shape[0], B.shape[1], 0) + B.astype('<f4').tobytes() + struct.pack('<i', len(products)))
        for A in products:
            f.write(struct.pack('<ii', A.shape[0], A.shape[1]) + A.astype('<f4').tobytes())
print(f'{len(groups)} groups, {sum(len(p) for _, p in groups)} products -> {out}')
