"""Summary of the W2 decode-step campaign (w2-step.py): validity, then the per-kernel and step views per arm.

Validity: exit 0, AC + High Power throughout, no GitHub Actions job on this Mac, and the arm's attention kernels present
(c24 runs dispatch attention.decode.v#, f16 runs don't). Canary (Larry 2026-12-09, W2's choice): fused up/gate and down,
which W2 doesn't touch; a run deviating more than 5% from the per-depth median of all runs is invalid.
Views: per-kernel GPU time per step (median of valid runs), and the step: decode tok/s per arm (median, spread), plus
the paired c24/f16 ratio of each ABBA round."""
import csv, json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
CANARY = ['qgemm.skinny.q#k.fused-up-gate', 'qgemm.skinny.q#k.down']
meta = {(r['arm'], r['depth'], r['round']): r for r in json.loads((out / 'runs.json').read_text())['rows']}
runs, invalid = {}, {}
for (arm, depth, rnd), m in sorted(meta.items(), key=lambda x: (x[0][1], x[0][2], x[0][0])):
    key = f'{arm}/{depth}-r{rnd}'
    p = out / arm / f'{depth}-r{rnd}'
    if m['exit'] != 0 or not (p / 'dispatch-profile.csv').is_file():
        invalid[key] = [f'exit {m["exit"]}']
        continue
    times = {r['label']: float(r['per_step_us']) for r in csv.DictReader(open(p / 'dispatch-profile.csv'))}
    runs[key] = dict(arm=arm, depth=depth, round=rnd, tok_s=m['decode_tok_s'], times=times)
    why = []
    if not m['power_ok']: why.append('power')
    if m['ci_running']: why.append('CI job running')
    if (arm == 'c24') != ('attention.decode.v#' in times): why.append('wrong attention kernels')
    if why: invalid[key] = why
for depth in sorted({r['depth'] for r in runs.values()}):
    group = {k: r for k, r in runs.items() if r['depth'] == depth}
    for kernel in CANARY:
        med = statistics.median(r['times'][kernel] for r in group.values())
        for k, r in group.items():
            dev = r['times'][kernel] / med - 1
            if abs(dev) > 0.05: invalid.setdefault(k, []).append(f'canary {kernel} {dev:+.1%}')
lines = ['Invalid runs: ' + ('; '.join(f'{k} ({", ".join(v)})' for k, v in invalid.items()) or 'none')]
for depth in sorted({r['depth'] for r in runs.values()}):
    valid = {k: r for k, r in runs.items() if r['depth'] == depth and k not in invalid}
    by = {a: [r for r in valid.values() if r['arm'] == a] for a in ('f16', 'c24')}
    if not all(by.values()):
        lines.append(f'\n{depth}: an arm has no valid run')
        continue
    labels = sorted({l for r in valid.values() for l in r['times']})
    def med(a, f): return statistics.median(f(r) for r in by[a])
    attn = lambda r: sum(t for l, t in r['times'].items() if l.startswith('attention.'))
    total = lambda r: sum(r['times'].values())
    lines.append(f'\n### {depth} keys: per-step GPU time, µs (median of valid runs; n = {len(by["f16"])} f16, {len(by["c24"])} c24)\n')
    lines.append('| kernel | f16 | c24 | change |')
    lines.append('|---|---:|---:|---:|')
    for l in labels:
        a, b = med('f16', lambda r: r['times'].get(l, 0.0)), med('c24', lambda r: r['times'].get(l, 0.0))
        lines.append(f'| {l} | {a:.1f} | {b:.1f} | {"" if not a or not b else f"{b / a - 1:+.1%}"} |')
    a, b = med('f16', attn), med('c24', attn)
    lines.append(f'| **attention (all)** | **{a:.1f}** | **{b:.1f}** | **{b - a:+.1f} µs ({b / a - 1:+.1%})** |')
    a, b = med('f16', total), med('c24', total)
    lines.append(f'| **step GPU total (profiled)** | **{a:.1f}** | **{b:.1f}** | **{b / a - 1:+.1%}** |')
    tok = {x: sorted(r['tok_s'] for r in by[x]) for x in by}
    t = {x: statistics.median(v) for x, v in tok.items()}
    lines.append(f'\nDecode tok/s (timed cycles, unprofiled): f16 {t["f16"]:.2f} (range {tok["f16"][0]:.2f}–{tok["f16"][-1]:.2f}, '
                 f'spread {(tok["f16"][-1] - tok["f16"][0]) / t["f16"]:.1%}); c24 {t["c24"]:.2f} (range {tok["c24"][0]:.2f}–'
                 f'{tok["c24"][-1]:.2f}, spread {(tok["c24"][-1] - tok["c24"][0]) / t["c24"]:.1%}); change {t["c24"] / t["f16"] - 1:+.1%}, '
                 f'{1000 / t["c24"] - 1000 / t["f16"]:+.3f} ms per token.')
    pairs = []
    for rnd in sorted({r['round'] for r in valid.values()}):
        f = [r for r in by['f16'] if r['round'] == rnd]; c = [r for r in by['c24'] if r['round'] == rnd]
        if f and c: pairs.append(c[0]['tok_s'] / f[0]['tok_s'])
    if pairs:
        lines.append(f'Paired rounds (c24/f16 within a round, {len(pairs)} pairs): median {statistics.median(pairs):.4f}, '
                     f'range {min(pairs):.4f}–{max(pairs):.4f}.')
text = '\n'.join(lines)
(out / 'summary.md').write_text(text + '\n')
print(text)
