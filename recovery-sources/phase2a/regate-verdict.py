"""Append re-gate verdict (Larry's rule, 2026-12-10, fixed before the final rounds) for w3-step.py output:
  17 and 32 rows (both arms TILED + AttentionF16): pass if the median of the per-round paired c25/f16 ratios is within
  +-1% (every round's ratio reported); the arms' output bits must also be identical (bitcheck.sh's verdict).
  64 rows (different kernels): strict, c25's median time <= f16's.
Validity as w3-step-summarize.py (exit, AC + High Power, no CI job, the arm's prefill mode, canaries within 5%).
usage: regate-verdict.py RUN_DIR [BITCHECK_DIR]"""
import csv, json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
CANARY = ['qgemm.skinny.q#k.fused-up-gate', 'qgemm.skinny.q#k.down']
rows, invalid = d['rows'], set()
times = {}
for i, r in enumerate(rows):
    p = out / r['arm'] / f"{r['depth']}-r{r['round']}" / 'dispatch-profile.csv'
    times[i] = {x['label']: float(x['per_step_us']) for x in csv.DictReader(open(p))} if p.is_file() else {}
    if r['exit'] != 0 or not r['power_ok'] or r['ci_running'] or r.get('prefill') != r['arm']:
        invalid.add(i)
for depth in {r['depth'] for r in rows}:
    idx = [i for i, r in enumerate(rows) if r['depth'] == depth and times[i]]
    for k in CANARY:
        vals = [times[i][k] for i in idx if k in times[i]]
        if not vals: continue
        med = statistics.median(vals)
        invalid.update(i for i in idx if abs(times[i][k] / med - 1) > 0.05)
lines = [f"Warm-up rounds: {d.get('warmups')}", f"Invalid runs: {sorted(invalid) or 'none'}", ""]
verdict = []
for depth in sorted({r['depth'] for r in rows}):
    valid = [r for i, r in enumerate(rows) if i not in invalid and r['depth'] == depth]
    for k in ('17', '32', '64'):
        by = {a: {r['round']: r['appends_ms'][k] for r in valid if r['arm'] == a and k in r['appends_ms']} for a in ('f16', 'c25')}
        rounds = sorted(set(by['f16']) & set(by['c25']))
        ratios = [by['c25'][n] / by['f16'][n] for n in rounds]
        mf, mc = statistics.median(by['f16'].values()), statistics.median(by['c25'].values())
        if k in ('17', '32'):
            med = statistics.median(ratios)
            ok = abs(med - 1) <= 0.01
            rule = f"paired c25/f16 median {med:.4f} (rounds: {', '.join(f'{x:.4f}' for x in ratios)}) within +-1%"
        else:
            ok = mc <= mf
            rule = f"strict c25 {mc:.2f} <= f16 {mf:.2f} ms ({mc / mf - 1:+.1%})"
        verdict.append(ok)
        lines.append(f"{depth} keys, {k:>2} rows: f16 {mf:.2f} ms, c25 {mc:.2f} ms; {rule} -> {'PASS' if ok else 'FAIL'}")
if len(sys.argv) > 2 and (Path(sys.argv[2]) / 'verdict.txt').is_file():
    bits = (Path(sys.argv[2]) / 'verdict.txt').read_text()
    lines += ["", "Bit check (bitcheck.sh):", bits.strip()]
    verdict.append('UNEXPECTED' not in bits and 'DIFFERENT' not in bits)
else:
    lines += ["", "Bit check: pending"]
    verdict.append(None)
lines += ["", "Rule (Larry, 2026-12-10): 17 and 32 rows pass if the paired c25/f16 ratio is within +-1% (median of the "
          "per-round ratios) and the arms' output bits are identical; 64 rows strict c25 <= f16.",
          "Verdict: " + ("FAIL" if not all(v for v in verdict if v is not None) else "PENDING (bit check)" if None in verdict else "PASS")]
text = '\n'.join(lines)
(out / 'verdict.md').write_text(text + '\n')
print(text)
