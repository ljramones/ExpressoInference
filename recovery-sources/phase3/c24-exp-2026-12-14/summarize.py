"""Phase 3 item A: the C2.4 exp timing tables from C24ExpProbe#speed's JSON lines (one file per process).

Per case (keys, rows) and arm: GPU us per call (median, min, max over rounds) per process; then software minus each arm,
paired within each round, per process and pooled over the processes (median, min, max, IQR, n), in us per layer and in ms
per token (x 32 layers). The bound is software minus hw-exp2-fast; software minus software-recompiled is the noise floor.
Usage: summarize.py SPEED_DIR   (reads SPEED_DIR/c24-exp-speed-*.jsonl; prints markdown)
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LAYERS = 32
d = Path(sys.argv[1])
files = sorted(d.glob('c24-exp-speed-*.jsonl'))
if not files:
    sys.exit(f'MISSING INPUT: {d}/c24-exp-speed-*.jsonl')
cells = defaultdict(lambda: defaultdict(dict))   # (keys, rows) -> (tag, round) -> arm -> gpu_us
walls = defaultdict(lambda: defaultdict(dict))
meds = defaultdict(lambda: defaultdict(dict))   # encoder mode: the median encoder's GPU us per call
headers = {}
for f in files:
    for line in open(f):
        r = json.loads(line)
        if r.get('header'):
            headers[(r['keys'], r.get('rows', 1))] = r
        elif 'round' in r:
            k = (r['keys'], r.get('rows', 1))
            cells[k][(r['tag'], r['round'])][r['arm']] = r['gpu_us']
            if 'wall_us' in r:
                walls[k][(r['tag'], r['round'])][r['arm']] = r['wall_us']
            if 'gpu_median_encoder_us' in r:
                meds[k][(r['tag'], r['round'])][r['arm']] = r['gpu_median_encoder_us']


def q(v, f):
    s = sorted(v)
    at = f * (len(s) - 1)
    lo, hi = int(at), min(int(at) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (at - lo)


arms = ['software', 'software-recompiled', 'hw-exp2-fast', 'hw-exp2-precise', 'exp-free']
tags = sorted({t for k in cells for (t, _) in cells[k]})
out = [f'Processes: {", ".join(tags)}; files: {", ".join(f.name for f in files)}', '']
for k in sorted(cells):
    keys, rows = k
    h = headers.get(k, {})
    rounds = cells[k]
    out.append(f'### {keys} keys, {rows} row{"s" if rows > 1 else ""} per pass (NSG {h.get("nsg")}, {h.get("copies")} KV copies, '
               f'{h.get("kv_bytes", 0) * h.get("copies", 0) / 2**20:.0f} MiB cycled)')
    out.append('')
    out.append('| arm | ' + ' | '.join(f'{t}: GPU us per call, median [min, max]' for t in tags) + ' | KV GB/s (pooled median) |')
    out.append('|---|' + '---:|' * (len(tags) + 1))
    sw_pooled = [v['software'] for v in rounds.values() if 'software' in v]
    for a in arms:
        row = [a]
        pooled = []
        for t in tags:
            v = [c[a] for (tt, _), c in rounds.items() if tt == t and a in c]
            pooled += v
            row.append(f'{st.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]' if v else '-')
        row.append(f'{h.get("kv_bytes", 0) / st.median(pooled) / 1e3:.1f}' if pooled else '-')
        out.append('| ' + ' | '.join(row) + ' |')
    out.append('')
    out.append('| software minus | process | n | us per call: median [min, max] (IQR) | ms per token (x32): median [min, max] | % of software |')
    out.append('|---|---|---:|---:|---:|---:|')
    for a in arms[1:]:
        for t in tags + ['pooled']:
            diffs = [c['software'] - c[a] for (tt, _), c in rounds.items() if (t == 'pooled' or tt == t) and a in c and 'software' in c]
            if not diffs:
                continue
            m = st.median(diffs)
            sw = st.median([c['software'] for (tt, _), c in rounds.items() if t == 'pooled' or tt == t])
            out.append(f'| {a} | {t} | {len(diffs)} | {m:+.3f} [{min(diffs):+.3f}, {max(diffs):+.3f}] ({q(diffs, .25):+.3f}..{q(diffs, .75):+.3f}) | '
                       f'{m * LAYERS / 1e3:+.4f} [{min(diffs) * LAYERS / 1e3:+.4f}, {max(diffs) * LAYERS / 1e3:+.4f}] | {100 * m / sw:+.2f}% |')
    if meds.get(k):
        out.append('')
        out.append('Robustness check (encoder mode): the same paired differences on each round\'s median encoder (GPU us per call), pooled:')
        out.append('')
        out.append('| software minus | n | us per call: median [min, max] (IQR) | ms per token (x32) |')
        out.append('|---|---:|---:|---:|')
        for a in arms[1:]:
            diffs = [c['software'] - c[a] for c in meds[k].values() if a in c and 'software' in c]
            if diffs:
                m = st.median(diffs)
                out.append(f'| {a} | {len(diffs)} | {m:+.3f} [{min(diffs):+.3f}, {max(diffs):+.3f}] ({q(diffs, .25):+.3f}..{q(diffs, .75):+.3f}) | {m * LAYERS / 1e3:+.4f} |')
    out.append('')
print('\n'.join(out))
