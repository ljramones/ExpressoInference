"""Phase 3 shared KV read: paired differences between arms from C24ExpProbe#speed's JSON lines (one file per process).

Per depth (keys, 1 row): each arm's GPU us per layer (median per process), then for each pair (a, b) the per-round paired
difference a - b, pooled over the processes: median [min, max] (IQR), n, in us per layer and ms per token (x 32 layers).
Positive means b is faster. Usage: summarize.py SPEED_DIR   (reads SPEED_DIR/c24-exp-*.jsonl; prints markdown)
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LAYERS = 32
PAIRS = [
    ('software', 'shared-v2-software', 'v2 (kvg4, MLX shape) shared read, software exp: current - v2 (the net saving)'),
    ('shared-v2-software', 'shared-v2-software-recompiled', 'control: v2 - v2 recompiled (same bits)'),
    ('shared-v2-software', 'shared-v2-hw-exp2-fast', 'the exp bound on v2: v2 software - v2 hardware exp2'),
    ('shared-v2-software', 'shared-v2-exp-free', 'the exp floor on v2: v2 software - v2 exp-free'),
    ('software', 'shared-v2-hw-exp2-fast', 'current software - v2 with the hardware exp2 (the most any exp change could add)'),
    ('software', 'shared-software', 'the shared KV read (software exp): current - shared'),
    ('shared-software', 'shared-software-recompiled', 'control: shared - shared recompiled (same bits)'),
    ('shared-software', 'shared-hw-exp2-fast', 'the exp bound on the shared kernel: shared software - shared hardware exp2'),
    ('shared-software', 'shared-exp-free', 'the exp floor on the shared kernel: shared software - shared exp-free'),
    ('software', 'hw-exp2-fast', 'the exp bound on the current kernel'),
    ('software', 'shared-hw-exp2-fast', 'current software - shared with the hardware exp2 (the most any exp change could add)'),
    ('software', 'shared-exp3', 'net with arm 3: current software - shared with the optimized software exp'),
    ('shared-software', 'shared-exp3', 'arm 3 on the shared kernel: shared software - shared optimized exp'),
]
d = Path(sys.argv[1])
files = sorted(d.glob('c24-exp-*.jsonl'))
if not files:
    sys.exit(f'MISSING INPUT: {d}/c24-exp-*.jsonl')
cells = defaultdict(lambda: defaultdict(dict))   # keys -> (tag, round) -> arm -> gpu_us
headers = {}
for f in files:
    for line in open(f):
        r = json.loads(line)
        if r.get('rows', 1) != 1:
            continue
        if r.get('header'):
            headers[r['keys']] = r
        elif 'round' in r:
            cells[r['keys']][(r['tag'], r['round'])][r['arm']] = r['gpu_us']


def q(v, f):
    s = sorted(v)
    at = f * (len(s) - 1)
    lo, hi = int(at), min(int(at) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (at - lo)


tags = sorted({t for k in cells for (t, _) in cells[k]})
out = [f'Processes: {", ".join(tags)}; files: {", ".join(f.name for f in files)}', '']
for keys in sorted(cells):
    h = headers.get(keys, {})
    rounds = cells[keys]
    arms = []
    for c in rounds.values():
        for a in c:
            if a not in arms:
                arms.append(a)
    out.append(f'### {keys} keys, 1 row (NSG {h.get("nsg")}, {h.get("copies")} KV copies, {h.get("kv_bytes", 0) * h.get("copies", 0) / 2**20:.0f} MiB cycled)')
    out.append('')
    out.append('| arm | ' + ' | '.join(f'{t}: GPU us per layer, median [min, max]' for t in tags) + ' |')
    out.append('|---|' + '---:|' * len(tags))
    for a in arms:
        row = [a]
        for t in tags:
            v = [c[a] for (tt, _), c in rounds.items() if tt == t and a in c]
            row.append(f'{st.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]' if v else '-')
        out.append('| ' + ' | '.join(row) + ' |')
    out.append('')
    out.append('| pair (a - b) | n | us per layer: median [min, max] (IQR) | ms per token (x32): median (IQR) | % of a | per process (ms/token) |')
    out.append('|---|---:|---:|---:|---:|---|')
    for a, b, what in PAIRS:
        diffs = [c[a] - c[b] for c in rounds.values() if a in c and b in c]
        if not diffs:
            continue
        m = st.median(diffs)
        base = st.median([c[a] for c in rounds.values() if a in c])
        per = []
        for t in tags:
            dt = [c[a] - c[b] for (tt, _), c in rounds.items() if tt == t and a in c and b in c]
            if dt:
                per.append(f'{st.median(dt) * LAYERS / 1e3:+.4f}')
        out.append(f'| {what} | {len(diffs)} | {m:+.3f} [{min(diffs):+.3f}, {max(diffs):+.3f}] ({q(diffs, .25):+.3f}..{q(diffs, .75):+.3f}) | '
                   f'{m * LAYERS / 1e3:+.4f} ({q(diffs, .25) * LAYERS / 1e3:+.4f}..{q(diffs, .75) * LAYERS / 1e3:+.4f}) | {100 * m / base:+.2f}% | {" / ".join(per)} |')
    out.append('')
print('\n'.join(out))
