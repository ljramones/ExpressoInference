"""Summary of the W3 gate campaign (w3-step.py): validity, prompt tok/s per arm, paired ratios, and the gate.

Validity: exit 0, AC + High Power, no GitHub Actions job on this Mac, the arm's prefill mode recorded, and the canary
(fused up/gate and down from each run's profiled decode cycle, within 5% of the per-depth median of all measured runs).
Gate (Larry, 2026-12-10): c25 >= 450 prompt tok/s at 32K, no regression at 4K (c25 >= f16), and no regression at any
engine append (c25's median time <= f16's) over the 8K and 32K prefixes."""
import csv, json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
CANARY = ['qgemm.skinny.q#k.fused-up-gate', 'qgemm.skinny.q#k.down']
runs, invalid = {}, {}
for r in d['rows']:
    key = f"{r['arm']}/{r['depth']}-r{r['round']}"
    p = out / r['arm'] / f"{r['depth']}-r{r['round']}"
    why = []
    if r['exit'] != 0: why.append(f"exit {r['exit']}")
    if not r['power_ok']: why.append('power')
    if r['ci_running']: why.append('CI job running')
    if r.get('prefill') != r['arm']: why.append(f"prefill mode {r.get('prefill')}")
    times = {x['label']: float(x['per_step_us']) for x in csv.DictReader(open(p / 'dispatch-profile.csv'))} if (p / 'dispatch-profile.csv').is_file() else {}
    runs[key] = dict(r, times=times)
    if why: invalid[key] = why
for depth in sorted({r['depth'] for r in runs.values()}):
    group = {k: r for k, r in runs.items() if r['depth'] == depth and r['times']}
    for kernel in CANARY:
        vals = [r['times'][kernel] for r in group.values() if kernel in r['times']]
        if not vals: continue
        med = statistics.median(vals)
        for k, r in group.items():
            dev = r['times'][kernel] / med - 1
            if abs(dev) > 0.05: invalid.setdefault(k, []).append(f'canary {kernel} {dev:+.1%}')
lines = [f"Warm-up rounds (stability rule): {d.get('warmups')}",
         'Invalid runs: ' + ('; '.join(f'{k} ({", ".join(v)})' for k, v in invalid.items()) or 'none')]
result = {}
for depth in sorted({r['depth'] for r in runs.values()}):
    valid = [r for k, r in runs.items() if r['depth'] == depth and k not in invalid]
    by = {a: sorted(r['prompt_tok_s'] for r in valid if r['arm'] == a) for a in ('f16', 'c25')}
    if not all(by.values()):
        lines.append(f'\n{depth}: an arm has no valid run'); continue
    m = {a: statistics.median(v) for a, v in by.items()}
    result[depth] = m
    pairs = []
    for rnd in sorted({r['round'] for r in valid}):
        f = [r for r in valid if r['round'] == rnd and r['arm'] == 'f16']; c = [r for r in valid if r['round'] == rnd and r['arm'] == 'c25']
        if f and c: pairs.append(c[0]['prompt_tok_s'] / f[0]['prompt_tok_s'])
    lines.append(f"\n{depth} keys, prompt tok/s: f16 {m['f16']:.1f} (range {by['f16'][0]:.1f}-{by['f16'][-1]:.1f}, n={len(by['f16'])}); "
                 f"c25 {m['c25']:.1f} (range {by['c25'][0]:.1f}-{by['c25'][-1]:.1f}, n={len(by['c25'])}); change {m['c25'] / m['f16'] - 1:+.1%}; "
                 f"time to first token {depth / m['f16']:.2f} s -> {depth / m['c25']:.2f} s.")
    if pairs:
        lines.append(f'Paired rounds (c25/f16, {len(pairs)}): median {statistics.median(pairs):.4f}, range {min(pairs):.4f}-{max(pairs):.4f}.')
    ks = sorted({int(k) for r in valid for k in (r.get('appends_ms') or {})})
    if ks:
        lines.append(f'Engine appends over the {depth}-token prefix (median ms of runs\' medians; c25 vs f16):')
        for k in ks:
            t = {a: statistics.median(r['appends_ms'][str(k)] for r in valid if r['arm'] == a and str(k) in r['appends_ms']) for a in ('f16', 'c25')}
            ok = t['c25'] <= t['f16']
            result.setdefault('appends', []).append((depth, k, ok))
            lines.append(f"  {k:>3} rows: f16 {t['f16']:.2f} ms, c25 {t['c25']:.2f} ms ({t['c25'] / t['f16'] - 1:+.1%}) {'ok' if ok else 'REGRESSION'}")
gate = []
if 32768 in result: gate.append(f"32K: c25 {result[32768]['c25']:.1f} tok/s {'>=' if result[32768]['c25'] >= 450 else '<'} 450 -> {'PASS' if result[32768]['c25'] >= 450 else 'MISS'}")
if 4096 in result: gate.append(f"4K: c25 {result[4096]['c25']:.1f} vs f16 {result[4096]['f16']:.1f} -> {'PASS (no regression)' if result[4096]['c25'] >= result[4096]['f16'] else 'REGRESSION'}")
if result.get('appends'):
    bad = [f'{k} rows at {d}' for d, k, ok in result['appends'] if not ok]
    gate.append('appends: ' + ('PASS (no regression at any)' if not bad else 'REGRESSION at ' + ', '.join(bad)))
lines.append('\nGate: ' + '; '.join(gate))
text = '\n'.join(lines)
(out / 'summary.md').write_text(text + '\n')
print(text)
