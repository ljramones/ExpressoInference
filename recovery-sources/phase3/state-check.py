"""Two clock states after a prefill (the maintainer, 2026-12-14 09:45, note 1): per-state medians for every engine.

ExpressoInference: each run's long-prompt request (generate() over the whole prompt from an empty session, decode right after
the prefill) is classed by its GPU ms per step against the same run's generate() cycle (after a warm-up cycle): slow if the
ratio is above SLOW (1.05). llama.cpp (llama-bench -d) and MLX (mlx_lm benchmark) time decode right after their depth prefill,
so their per-run tok/s is the comparable figure: a run is slow if it is more than 5% below its engine and depth's median.
Usage: state-check.py RUNS.JSONL... (each a campaign's runs.jsonl); prints markdown.
"""
import json
import statistics as st
import sys
from pathlib import Path

SLOW = 1.05
if len(sys.argv) < 2:
    sys.exit(__doc__)
ei, other = {}, {}
skipped = []   # measured runs the classification can't use (missing data): reported, never silently dropped (2026-12-14)
for f in sys.argv[1:]:
    p = Path(f)
    if not p.is_file():
        sys.exit(f'MISSING INPUT: {p}')
    camp = p.parts[-3] if p.parent.name in ('campaign', 'clean') else p.parts[-2]
    for line in open(p):
        r = json.loads(line)
        if r.get('exit') != 0 or r.get('kind') != 'run':
            continue
        eng = r.get('engine') or 'ei'
        if eng == 'ei':
            q, g = r.get('request') or {}, r.get('generation') or {}
            if not isinstance(g, dict) or not q.get('gpu_ms_p50') or not g.get('gpu_ms_p50'):
                skipped.append(f"{camp} n={r.get('n')} {r.get('depth')}: no request or generate() GPU p50")
                continue
            arm = r.get('arm_name') or r.get('arm') or 'ei'
            ratio = q['gpu_ms_p50'] / g['gpu_ms_p50']
            ei.setdefault((camp, r['depth'], arm), []).append((ratio > SLOW, q['gpu_ms_p50'], ratio, r['started'][5:16]))
        else:
            other.setdefault((eng, r['depth']), []).append((r['generation_tok_s'], camp, r['started'][5:16]))

L = ['## ExpressoInference: the request (decode right after a prefill), GPU ms per step', '',
     f'Slow = request GPU / the same run\'s generate() GPU > {SLOW}.', '',
     '| Campaign | Depth | Arm | Runs | Slow | Fast-state median (ratio) | Slow-state median (ratio) |', '|---|---:|---|---:|---:|---|---|']
tot = {}
for (camp, d, arm), v in sorted(ei.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
    f = [x for x in v if not x[0]]
    s = [x for x in v if x[0]]
    t = tot.setdefault(d, [0, 0])
    t[0] += len(v)
    t[1] += len(s)
    fm = f'{st.median(x[1] for x in f):.2f} ({st.median(x[2] for x in f):.3f})' if f else '—'
    sm = f'{st.median(x[1] for x in s):.2f} ({st.median(x[2] for x in s):.3f})' if s else '—'
    L.append(f'| {camp} | {d} | {arm} | {len(v)} | {len(s)} | {fm} | {sm} |')
L += [''] + [f'- {d}: {s} of {n} requests in the slow state.' for d, (n, s) in sorted(tot.items())] + ['']
L += ['## llama.cpp and MLX: decode right after the depth prefill, tok/s per run', '',
      '| Engine | Depth | Runs | Median | Min | Max | Spread | Runs > 5% below the median |', '|---|---:|---:|---:|---:|---:|---:|---:|']
for (eng, d), v in sorted(other.items()):
    x = [a for a, _, _ in v]
    m = st.median(x)
    L.append(f'| {eng} | {d} | {len(x)} | {m:.2f} | {min(x):.2f} | {max(x):.2f} | {(max(x) / min(x) - 1) * 100:.2f}% | '
             f'{sum(1 for a in x if a < m * 0.95)} |')
L += ['', f'Measured runs skipped for missing data: {len(skipped)}'] + [f'- {s}' for s in skipped]
print('\n'.join(L))
