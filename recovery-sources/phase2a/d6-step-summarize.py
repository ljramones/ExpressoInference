"""Summary of the D6 timing (d6-step.py): validity, then per depth and append size the median append time per arm and the
paired d6/w3 ratio (median of the per-round ratios), with the prompt as the control.

A run counts if d6-step.py accepted it (exit 0, AC + High Power, no CI job during the run, canaries within 5% of the
running reference) and its canaries also lie within 5% of the final per-depth median of all accepted runs."""
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
env = json.loads((out / 'environment.json').read_text())
CANARY, BAND = env['canary'], env['band']
rows = [r for r in d['rows'] if not r['invalid']]
late = []
for depth in sorted({r['depth'] for r in rows}):
    group = [r for r in rows if r['depth'] == depth]
    for k in CANARY:
        med = statistics.median(r['canary_us'][k] for r in group)
        for r in group:
            if abs(r['canary_us'][k] / med - 1) > BAND:
                r['invalid'] = [f'canary {k} {r["canary_us"][k] / med - 1:+.1%} (final median)']
                late.append(f"{r['arm']}/{depth}-r{r['round']}")
rows = [r for r in rows if not r['invalid']]
flagged = [f"{r['arm']}/{r['depth']}-r{r['round']}: {', '.join(r['invalid'])}" for r in d['rows'] if r['invalid']]
lines = [f"Kernel jars (SHA-256, identical in both arms): {env['kernel_jars_sha256']['w3']}",
         f"Warm-up rounds (stability rule): {d['warmups']}",
         f"Rejected and repeated during the campaign: {len(d['rejected'])} "
         + str(sorted({', '.join(r['invalid']) for r in d['rejected']})),
         'Rounds without a valid run after 3 attempts: ' + ('; '.join(flagged) or 'none'),
         'Invalid against the final canary median: ' + (', '.join(late) or 'none'), '']
lines.append('| Depth | Cell | w3 | d6 | Change | Paired d6/w3 (range) | Rounds |')
lines.append('|---:|---|---:|---:|---:|---|---:|')
for depth in sorted({r['depth'] for r in rows}):
    group = [r for r in rows if r['depth'] == depth]
    cells = [('prompt tok/s', lambda r: r['prompt_tok_s'])] + [
        (f'{a} rows, ms', (lambda a: lambda r: r['appends_ms'].get(a))(a)) for a in sorted(group[0]['appends_ms'], key=int)]
    for name, get in cells:
        by = {arm: [get(r) for r in group if r['arm'] == arm and get(r)] for arm in ('w3', 'd6')}
        if not all(by.values()):
            continue
        med = {a: statistics.median(v) for a, v in by.items()}
        ratios = []
        for rnd in sorted({r['round'] for r in group}):
            pair = {r['arm']: get(r) for r in group if r['round'] == rnd}
            if pair.get('w3') and pair.get('d6'):
                ratios.append(pair['d6'] / pair['w3'])
        paired = f"{statistics.median(ratios):.4f} ({min(ratios):.4f}-{max(ratios):.4f})" if ratios else '-'
        lines.append(f"| {depth} | {name} | {med['w3']:.2f} | {med['d6']:.2f} | {med['d6'] / med['w3'] - 1:+.1%} | {paired} | {len(ratios)} |")
text = '\n'.join(lines)
(out / 'summary.md').write_text(text + '\n')
print(text)
