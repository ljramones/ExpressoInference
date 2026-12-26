"""Window D (2026-12-13), item 3: one table of the per-shape single-row GEMV comparison, cold weights, unprofiled, one GEMV in
flight. Cells are µs per call (GB/s on each engine's own weight bytes). Sources in WINDOW_DIR: ours-first.txt and
ours-again.txt (DMK CacheBoundaryProbe#shapes), llama/results.jsonl (b12977 fork and stock), mlx/mlx-qmv.jsonl (serial
mode; the fold-linked shapes show the net figure, an estimate), magnitude/results.jsonl (e103c75c2, untuned default).
MLX's checkpoint is 4-bit affine everywhere (0.5625 B per weight), so it has no Q6_K rows.
Usage: gemv-collate.py WINDOW_DIR (writes WINDOW_DIR/gemv-compare.md)
"""
import json
import re
import sys
from pathlib import Path

w = Path(sys.argv[1])


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip().startswith('{')] if p.is_file() else []


def ours(p):
    rows = {}
    if not p.is_file():
        return rows
    for line in p.read_text().splitlines():
        if line.startswith('(discarded)') or '|' not in line or line.startswith('GEMV-SHAPES'):
            continue
        f = [x.strip() for x in line.split(' | ')]
        rows[f[0]] = (float(f[3]), float(f[4]), f[5])
    return rows


o1, o2 = ours(w / 'ours-first.txt'), ours(w / 'ours-again.txt')
# the rerun with the engine's residual routes (o, down; 2026-12-13 after ladder C) replaces the first runs' down cells
for k, v in ours(w / 'ours-residual.txt').items():
    o1[k] = v; o2.pop(k, None)
llama = [r for r in jl(w / 'llama/results.jsonl') if 'us_per_call' in r]
mlx = [r for r in jl(w / 'mlx/mlx-qmv.jsonl') if r.get('kind') == 'qmv']
mag = [r for r in jl(w / 'magnitude/results.jsonl') if 'us' in r]


def cell(us, gbs, flag=''):
    return f'{us:.2f} ({gbs:.0f}){flag}'


def ours_cell(name):
    a, b = o1.get(name), o2.get(name)
    if not a and not b:
        return '—'
    parts = [cell(x[0], x[1], '' if x[2].isdigit() and int(x[2]) < 8 else '*') for x in (a, b) if x]
    return ' / '.join(parts)


def llama_cell(build, subjects, typ):
    v = [r for r in llama if r['build'] == build and r['subject'] in subjects and r['type'] == typ]
    return ' / '.join(cell(r['us_per_call'], r['gbps'], '' if r.get('settled') else '*') for r in v) or '—'


def mlx_cell(subjects, mode='serial'):
    v = [r for r in mlx if r['subject'] in subjects and r['mode'] == mode]
    out = []
    for r in v:
        if r.get('link') == 'fold' and r.get('us_net'):
            out.append(cell(r['us_net'], r['gbps_net'], '†' + ('' if r.get('settled') else '*')))
        else:
            out.append(cell(r['us_per_call'], r['gbps'], '' if r.get('settled') else '*'))
    return ' / '.join(out) or '—'


def mag_cell(subjects, typ):
    v = [r for r in mag if r['subject'] in subjects and r['type'] == typ and r.get('choice', 'default') == 'default']
    return ' / '.join(cell(r['us'], r['gbps'], '' if r.get('agreed_1pct') else '*') for r in v) or '—'


ROWS = [
    ('q, o: 4096×4096 Q4_K', 'q / o 4096x4096 Q4_K', ['attn_q', 'attn_output'], 'q4_K', ['q_proj', 'o_proj'], ['attn_q', 'attn_output']),
    ('k, v: 1024×4096 Q4_K', 'k 1024x4096 Q4_K', ['attn_k', 'attn_v_q4k'], 'q4_K', ['k_proj', 'v_proj'], ['attn_k', 'attn_v_q4k']),
    ('v: 1024×4096 Q6_K', 'v 1024x4096 Q6_K', ['attn_v_q6k'], 'q6_K', [], ['attn_v_q6k']),
    ('gate, up: 14336×4096 Q4_K', 'up 14336x4096 Q4_K', ['ffn_gate', 'ffn_up'], 'q4_K', ['gate_proj', 'up_proj'], ['ffn_gate', 'ffn_up']),
    ('gate+up fused: 2×14336×4096 Q4_K', 'up+gate fused 2x14336x4096 Q4_K', [], 'q4_K', [], ['ffn_gate_up_fused']),
    ('down: 4096×14336 Q4_K', 'down 4096x14336 Q4_K', ['ffn_down_q4k'], 'q4_K', ['down_proj'], ['ffn_down_q4k']),
    ('down: 4096×14336 Q6_K', 'down 4096x14336 Q6_K', ['ffn_down_q6k'], 'q6_K', [], ['ffn_down_q6k']),
    ('head: 128256×4096 Q6_K', 'head 128256x4096 Q6_K', ['output'], 'q6_K', ['lm_head'], ['output']),
    ('o with the residual add (engine route)', 'o 4096x4096 Q4_K (residual)', [], '', [], []),
    ('q|k|v fused: 6144×4096 Q4_K', 'q|k|v fused 6144x4096 Q4_K', [], '', [], []),
    ('q|k|v 1-row, Q4_K v', 'q|k|v 1-row, Q4_K v', [], '', [], []),
    ('q|k|v 1-row, Q6_K v', 'q|k|v 1-row, Q6_K v', [], '', [], []),
]
L = [f'# Per-shape single-row GEMV, cold, unprofiled, one in flight ({w.name})', '',
     'µs per call (GB/s on the engine\'s own weight bytes). Ours: first / again (drift check). Two subjects at one shape: '
     'separated by "/". * = did not settle within 1%. † = MLX fold-linked: net of a measured ~2.5 µs dependency kernel '
     '(an estimate). Magnitude: untuned default configuration (its tuner may choose otherwise at run time).', '',
     '| Shape | Ours (engine route) | llama.cpp fork | llama.cpp stock | MLX (4-bit affine) | MLX independent | Magnitude |',
     '|---|---|---|---|---|---|---|']
for label, on, ls, lt, ms, gs in ROWS:
    L.append(f'| {label} | {ours_cell(on)} | {llama_cell("fork", ls, lt) if ls else "—"} | {llama_cell("stock", ls, lt) if ls else "—"} | '
             f'{mlx_cell(ms) if ms else "—"} | {mlx_cell(ms, "independent") if ms else "—"} | {mag_cell(gs, lt) if gs else "—"} |')
(w / 'gemv-compare.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
