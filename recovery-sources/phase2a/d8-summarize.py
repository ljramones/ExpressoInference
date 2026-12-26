"""Summary of the D8 timing (d8-step.py): per depth, each arm's median decode and prompt tok/s and 1/4/16-token append
time over the valid runs, and the paired fast-exact/default ratio (median of the per-round ratios, with the range).
D8 gate: decode ratio >= 0.85 (fast exact within 15% of default mode)."""
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
rows = [r for r in d['rows'] if not r.get('invalid')]
lines = [f"Warm-up: {d['warmups']}", f"Rejected and repeated: {len(d['rejected'])} " + str([', '.join(r.get('invalid', [])) for r in d['rejected']]), '',
         '| Depth | Cell | default | fast exact | Paired fast/default (range) | Rounds |', '|---:|---|---:|---:|---|---:|']
verdict = []
for depth in sorted({r['depth'] for r in rows}):
    at = [r for r in rows if r['depth'] == depth]
    cells = [('decode tok/s', lambda r: r['decode_tok_s']), ('prompt tok/s', lambda r: r['prompt_tok_s'])]
    for k in sorted({k for r in at for k in r.get('appends_ms', {})}, key=int):
        cells.append((f'{k}-token append, ms', lambda r, k=k: r['appends_ms'].get(k)))
    for name, get in cells:
        by = {a: {r['round']: get(r) for r in at if r['arm'] == a and get(r)} for a in ('default', 'fast-exact')}
        rounds = sorted(set(by['default']) & set(by['fast-exact']))
        if not rounds:
            continue
        ratios = [by['fast-exact'][n] / by['default'][n] for n in rounds]
        med = statistics.median(ratios)
        lines.append(f"| {depth} | {name} | {statistics.median(by['default'].values()):.2f} | {statistics.median(by['fast-exact'].values()):.2f} | "
                     f"{med:.4f} ({min(ratios):.4f}-{max(ratios):.4f}) | {len(rounds)} |")
        if name == 'decode tok/s':
            verdict.append(f"{depth}: decode fast/default {med:.4f} -> D8 {'PASS' if med >= 0.85 else 'FAIL'} (bar 0.85)")
lines += [''] + verdict
text = '\n'.join(lines)
print(text)
(out / 'summary.md').write_text(text + '\n')
