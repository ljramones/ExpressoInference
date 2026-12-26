"""Summary of the W5 append speed check (w5-append-step.py): per depth, each arm's median decode and prompt tok/s and 1/4/16-token append
time over the valid runs, and the paired fast-exact/default ratio (median of the per-round ratios, with the range).
D8 gate: decode ratio >= 0.85 (fast exact within 15% of default mode)."""
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
rows = [r for r in d['rows'] if not r.get('invalid')]
lines = [f"Warm-up: {d['warmups']}", f"Rejected and repeated: {len(d['rejected'])} " + str([', '.join(r.get('invalid', [])) for r in d['rejected']]), '',
         '| Depth | Cell | pre-W5 | W5 | Paired W5/pre-W5 (range) | Rounds |', '|---:|---|---:|---:|---|---:|']
verdict = []
for depth in sorted({r['depth'] for r in rows}):
    at = [r for r in rows if r['depth'] == depth]
    cells = [('generate() tok/s (figure of record)', lambda r: r.get('generation_tok_s')), ('decode() tok/s (logits read back)', lambda r: r['decode_tok_s']), ('prompt tok/s', lambda r: r['prompt_tok_s'])]
    for k in sorted({k for r in at for k in r.get('appends_ms', {})}, key=int):
        cells.append((f'{k}-token append, ms', lambda r, k=k: r['appends_ms'].get(k)))
    for name, get in cells:
        by = {a: {r['round']: get(r) for r in at if r['arm'] == a and get(r)} for a in ('pre-w5', 'w5')}
        rounds = sorted(set(by['pre-w5']) & set(by['w5']))
        if not rounds:
            continue
        ratios = [by['w5'][n] / by['pre-w5'][n] for n in rounds]
        med = statistics.median(ratios)
        lines.append(f"| {depth} | {name} | {statistics.median(by['pre-w5'].values()):.2f} | {statistics.median(by['w5'].values()):.2f} | "
                     f"{med:.4f} ({min(ratios):.4f}-{max(ratios):.4f}) | {len(rounds)} |")
        if 'append' in name:
            verdict.append(f"{depth}: {name} W5/pre-W5 {med:.4f} -> {'no slower' if med <= 1.01 else 'SLOWER'} (1% noise allowance)")
lines += [''] + verdict
text = '\n'.join(lines)
print(text)
(out / 'summary.md').write_text(text + '\n')
