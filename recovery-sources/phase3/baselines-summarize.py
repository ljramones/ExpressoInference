"""Summary of baselines-campaign.py (Phase 3 overnight baselines, 2026-12-13): per depth and engine, the median generation
tok/s over rounds (range), ms per token, and EI's ratio to each engine paired within each round (median, range).
Figures: EI generate() tok/s (its 512 tokens over the cycle's time) and, apart, its per-step median; llama-bench's mean
over 128 tokens; mlx_lm.benchmark's mean generation tok/s. MLX reads ~8.6% fewer weight bytes per token than Q4_K_M
(bench/inputs.json), so % of floor normalizes for it. Usage: baselines-summarize.py CAMPAIGN_DIR (writes summary.md).
"""
import json
import statistics as st
import sys
from pathlib import Path

def invalid(r):
    """Why a run can't count (guards fail closed, 2026-12-14): a failed exit, or a validity check that failed, is missing or
    has no parsed result. An empty list means valid."""
    if r.get('exit') != 0:
        return [r.get('failed') or f"exit {r.get('exit')}"]
    why = []
    if r.get('power_ok') is not True:
        why.append(f"power_ok {r.get('power_ok')}")
    if r.get('ci_during_run') is not False:
        why.append(f"ci_during_run {r.get('ci_during_run')}")
    if r.get('sleep_events') != []:
        why.append(f"sleep events {r.get('sleep_events')}")
    if r.get('parse_error'):
        why.append(f"parse error {r['parse_error']}")
    if r.get('kind') == 'run' and not r.get('generation_tok_s'):
        why.append('no generation tok/s (result missing or unparsed)')
    return why


out = Path(sys.argv[1])
runs_file = out / 'runs.jsonl'
if not runs_file.is_file():
    sys.exit(f'MISSING INPUT: {runs_file}')
runs = [json.loads(l) for l in open(runs_file)]
ok = [r for r in runs if r.get('kind') == 'run' and not invalid(r)]
failed = [r for r in runs if invalid(r)]
depths = sorted({r['depth'] for r in runs})
engines = ['ei', 'llama', 'mlx']
NAME = {'ei': 'ExpressoInference', 'llama': 'llama.cpp b12977', 'mlx': 'MLX 0.32.5'}


def fmt_range(v, nd=2):
    return f'{st.median(v):.{nd}f} ({min(v):.{nd}f}–{max(v):.{nd}f})' if v else '—'


L = [f'# Phase 3 baselines ({out.name})', '',
     f'{len(ok)} measured runs, {len(failed)} failed. Display off, engines rotated per round, 90 s cool-down, GPU lock.', '']
for depth in depths:
    L += [f'## {depth}', '', '| Engine | Runs | tok/s, median (range) | ms per token | EI per-step median ms |', '|---|---:|---|---:|---:|']
    by = {e: [r for r in ok if r['depth'] == depth and r['engine'] == e] for e in engines}
    for e in engines:
        v = [r['generation_tok_s'] for r in by[e]]
        per_step = [r['generation']['inter_token_ms_p50'] for r in by[e] if e == 'ei' and r.get('generation')]
        L.append(f'| {NAME[e]} | {len(v)} | {fmt_range(v)} | {1000 / st.median(v):.2f} | '
                 f'{f"{st.median(per_step):.2f}" if per_step else "—"} |' if v else f'| {NAME[e]} | 0 | — | — | — |')
    L += ['', '| Pair | Rounds | EI / other tok/s, median (range) |', '|---|---:|---|']
    for e in ('llama', 'mlx'):
        if not by['ei'] or not by[e]:
            continue
        ratios = []
        for rnd in sorted({r['round'] for r in by['ei']} & {r['round'] for r in by[e]}):
            a = [r['generation_tok_s'] for r in by['ei'] if r['round'] == rnd]
            b = [r['generation_tok_s'] for r in by[e] if r['round'] == rnd]
            if a and b:
                ratios.append(a[0] / b[0])
        L.append(f'| EI / {NAME[e]} | {len(ratios)} | {fmt_range(ratios, 4)} |')
    L.append('')
L += [f'## Failures: {len(failed)}', ''] + [f'- n={r.get("n")} {r.get("engine")} {r.get("depth")}: exit {r.get("exit")} {"; ".join(invalid(r))}'
                                            for r in failed] + (['- none'] if not failed else [])
(out / 'summary.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
