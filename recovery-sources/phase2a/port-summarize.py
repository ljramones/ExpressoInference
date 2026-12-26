"""Summary of the SKINNY port's paired 1-row check (port-step.py): arm w5-preport (kernels 6cda209) against w5 (a472fd8)."""

import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
rows = [r for r in d['rows'] if not r.get('invalid')]
lines = [f"Warm-up: {d['warmups']}", f"Rejected and repeated: {len(d['rejected'])} " + str([', '.join(r.get('invalid', [])) for r in d['rejected']]), '',
         '| Depth | Cell | before the port | with the port | Paired port/no port (range) | Rounds |', '|---:|---|---:|---:|---|---:|']
verdict = []
for depth in sorted({r['depth'] for r in rows}):
    at = [r for r in rows if r['depth'] == depth]
    cells = [('generate() tok/s (figure of record)', lambda r: r.get('generation_tok_s')), ('decode() tok/s (logits read back)', lambda r: r['decode_tok_s']), ('prompt tok/s', lambda r: r['prompt_tok_s'])]
    for k in sorted({k for r in at for k in r.get('appends_ms', {})}, key=int):
        cells.append((f'{k}-token append, ms', lambda r, k=k: r['appends_ms'].get(k)))
    for name, get in cells:
        by = {a: {r['round']: get(r) for r in at if r['arm'] == a and get(r)} for a in ('w5-preport', 'w5')}
        rounds = sorted(set(by['w5-preport']) & set(by['w5']))
        if not rounds:
            continue
        ratios = [by['w5'][n] / by['w5-preport'][n] for n in rounds]
        med = statistics.median(ratios)
        lines.append(f"| {depth} | {name} | {statistics.median(by['w5-preport'].values()):.2f} | {statistics.median(by['w5'].values()):.2f} | "
                     f"{med:.4f} ({min(ratios):.4f}-{max(ratios):.4f}) | {len(rounds)} |")
        if 'append' in name:
            verdict.append(f"{depth}: {name} port/no port {med:.4f} -> {'no slower' if med <= 1.01 else 'SLOWER'} (1% noise allowance)")
        elif 'tok/s' in name and 'prompt' not in name:
            verdict.append(f"{depth}: {name} port/no port {med:.4f} -> {'no slower' if med >= 0.99 else 'SLOWER'} (1% noise allowance)")
lines += [''] + verdict
text = '\n'.join(lines)
print(text)
(out / 'summary.md').write_text(text + '\n')
