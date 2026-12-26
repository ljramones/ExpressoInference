"""Window E summary (2026-12-14, the maintainer's morning items 1 and 3b): item1-window-2026-12-14/.

- bw: dispatchbw's read-bandwidth variants per round, and the MLX 4 GiB sum (bench/bandwidth.py), the 498.7 GB/s reference;
- step: the synthetic decode step per round (S, S2, B, D, M), medians across rounds;
- EI: the frozen best arm at 4K and 32K, unprofiled generate() against its timed profiled cycle.
Usage: item1-summarize.py [DIR] (default item1-window-2026-12-14); writes DIR/summary.md.
"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'item1-window-2026-12-14')
for f in ('runs.jsonl',):
    if not (D / f).is_file():
        sys.exit(f'MISSING INPUT: {D / f}')
runs = [json.loads(l) for l in open(D / 'runs.jsonl')]
L = [f'# Window E ({D.name})', '', f'{len(runs)} runs, {sum(1 for r in runs if r["exit"] != 0)} non-zero exits.', '']
# guards fail closed (2026-12-14): a run that failed or an output file with nothing parsed is listed and fails the summary
problems = [f"run {r.get('n')} {r.get('engine')} ({r.get('depth')}): exit {r.get('exit')}" for r in runs if r['exit'] != 0]

# ---- bandwidth
bw = {}
for p in sorted(D.glob('bw-r*.txt')):
    parsed = 0
    for line in p.read_text().splitlines():
        m = re.match(r'bw (\S+)\s+tgs\s+(\d+) x\s+(\d+) \| 4 GiB:\s+([\d.]+) \(max\s+([\d.]+)\) \| 32 x 128 MiB cold:\s+(?:([\d.]+) \(max\s+([\d.]+)\)|-)', line)
        if m:
            k = f'{m[1]} {m[2]}x{m[3]}'
            bw.setdefault(k, []).append(tuple(float(x) if x else None for x in m.groups()[3:]))
            parsed += 1
    if not parsed:
        problems.append(f'{p.name}: no bandwidth line parsed')
mlx = []
for p in sorted(D.glob('mlx-bw-r*.txt')):
    t = p.read_text()
    m1, m2 = re.search(r'read_gb_s_median ([\d.]+)', t), re.search(r'read_gb_s_best ([\d.]+)', t)
    if m1 and m2:
        mlx.append((float(m1[1]), float(m2[1])))
    else:
        problems.append(f'{p.name}: no read_gb_s_median / read_gb_s_best')
L += ['## Read bandwidth (item 3b)', '',
      f'MLX 4 GiB sum (bench/bandwidth.py, wall-timed, the 498.7 reference): median per round '
      f'{", ".join(f"{a:.1f}" for a, _ in mlx) or "—"} GB/s; best {f"{max(b for _, b in mlx):.1f}" if mlx else "—"}.', '',
      '| Variant (kernel, threadgroups × threads) | 4 GiB, median of round medians | 4 GiB, max | 32 × 128 MiB cold, median | cold, max |',
      '|---|---:|---:|---:|---:|']
for k, v in bw.items():
    med4 = st.median(x[0] for x in v); mx4 = max(x[1] for x in v)
    cold = [x for x in v if x[2] is not None]
    L.append(f'| {k} | {med4:.1f} | {mx4:.1f} | ' + (f'{st.median(x[2] for x in cold):.1f} | {max(x[3] for x in cold):.1f} |' if cold else '— | — |'))
L.append('')

# ---- synthetic step
step = {}
for p in sorted(D.glob('step-r*.txt')):
    prof, parsed = None, 0
    for line in p.read_text().splitlines():
        m = re.match(r'step (\S+)\s*:', line)
        if m:
            prof = m[1]
            continue
        m = re.match(r'\s+(S2|S|B|D|M)\s+([\d.]+) ms', line)
        if m and prof:
            step.setdefault(prof, {}).setdefault(m[1], []).append(float(m[2]))
            parsed += 1
    if not parsed:
        problems.append(f'{p.name}: no step line parsed')
L += ['## Synthetic decode step (item 1): GPU ms per step, median of the rounds\' medians', '',
      '| Profile | S (serial) | S2 (pipeline switch each dispatch) | B (barrier each dispatch) | D (dependency barriers) | M (35 dispatches) | S − M | B − M | D − M | per removed dispatch: S / B / D (µs) |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for prof, modes in step.items():
    med = {k: st.median(v) for k, v in modes.items()}
    if 'M' in med:
        n = 389 - 35
        L.append(f'| {prof} | {med["S"]:.3f} | {med["S2"]:.3f} | {med["B"]:.3f} | {med["D"]:.3f} | {med["M"]:.3f} | '
                 f'{med["S"] - med["M"]:.3f} | {med["B"] - med["M"]:.3f} | {med["D"] - med["M"]:.3f} | '
                 f'{(med["S"] - med["M"]) * 1e3 / n:.2f} / {(med["B"] - med["M"]) * 1e3 / n:.2f} / {(med["D"] - med["M"]) * 1e3 / n:.2f} |')
    else:
        L.append(f'| {prof} (389 one-threadgroup dispatches) | {med["S"]:.3f} | {med["S2"]:.3f} | {med["B"]:.3f} | {med["D"]:.3f} | — | '
                 f'per dispatch: S {med["S"] * 1e3 / 389:.2f} µs, B {med["B"] * 1e3 / 389:.2f}, D {med["D"] * 1e3 / 389:.2f} | | | |')
L.append('')

# ---- EI profiled against unprofiled
L += ['## The best arm, profiled against unprofiled (item 1, instrumentation cost)', '',
      '| Depth | Unprofiled wall per token (generate tok/s) | Unprofiled per-step median | Unprofiled GPU per step (p50) | '
      'Profiled wall per token | Profiled GPU per step (p50) | Profiled dispatch encoder sum per step (p50) |',
      '|---|---:|---:|---:|---:|---:|---:|']
for d in (4096, 32768):
    s = D / f'ei-{d}' / 'summary.json'
    p = D / f'ei-{d}' / 'generation-profile-steps.csv'
    if not s.is_file() or not p.is_file():
        L.append(f'| {d} | missing ({s.name if not s.is_file() else p.name}) | | | | | |')
        problems.append(f'ei-{d}: missing {s.name if not s.is_file() else p.name}')
        continue
    g = json.loads(s.read_text())['generation']
    lines = p.read_text().splitlines()
    wall = int(re.search(r'wall_ns (\d+)', lines[0])[1]); toks = int(re.search(r'tokens (\d+)', lines[0])[1])
    rows = list(csv.DictReader(lines[1:]))
    gpu = st.median(int(r['gpu_ns']) for r in rows) / 1e6
    dsum = st.median(int(r['dispatch_gpu_ns']) for r in rows) / 1e6
    L.append(f'| {d} | {1000 / g["tok_s"]:.2f} ms | {g["inter_token_ms_p50"]:.2f} | {g["gpu_ms_p50"]:.2f} | '
             f'{wall / 1e6 / toks:.2f} ms | {gpu:.2f} | {dsum:.2f} |')
L.append('')
L += [f'## Problems: {len(problems)}', ''] + ([f'- {x}' for x in problems] or ['- none']) + ['']
(D / 'summary.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
sys.exit(1 if problems else 0)
