"""Summarize Phase 3a's first profile (profile-campaign.py). Writes OUT/summary.md.

Per depth, medians over the measured (non-warm-up) runs:
- wall per token through generate() = 1000 / generate() tok/s;
- generate()'s own GPU per token, unprofiled: the median step and the mean (replacing decode()'s stand-in, 1R item 5);
  decode()'s GPU per token beside it, for the record;
- host gap = wall - generate()'s GPU (median step);
- the vocab head, the final norm and every other label from the profiled generate() cycle (us per step);
- slow steps (> 105% of the run's median) in decode() and generate(), reported apart from the medians;
- the long-prompt request: time to first token (prompt included), the first 16 gaps against the last 64, slow steps;
- MLX: generate tok/s and prompt tok/s; both engines' % of floor (498.7 GB/s over bytes per token at the mean position).
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

BW = 498.7e9
BYTES = {('ei', 4096): 5.163e9, ('ei', 32768): 8.921e9, ('mlx', 4096): 4.767e9, ('mlx', 32768): 8.525e9}
GATE = {4096: 82.0, 32768: 47.5}


def need(p):
    if not p.is_file():
        sys.exit(f'MISSING INPUT: {p}')
    return p


def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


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


def rng(v):
    v = [x for x in v if x is not None]
    return f'{min(v):.2f}-{max(v):.2f}' if v else '-'


out = Path(sys.argv[1])
recs = [json.loads(l) for l in open(need(out / 'runs.jsonl'))]
runs = [r for r in recs if r.get('kind') == 'run' and not invalid(r)]
failed = [r for r in recs if invalid(r)]
L = [f'# Phase 3a: first profile on the 2b head ({out.name})', '',
     f"Runs: {len(runs)} measured, {sum(1 for r in recs if r.get('kind') == 'warmup')} warm-ups, {len(failed)} failed. "
     'Display off, ABBA-interleaved with MLX in the same session, 90 s cool-down, GPU lock per run.', '']

L += ['## Wall / GPU / host gap per token through generate() (replaces 1R\'s decode() stand-in)', '',
      '| Depth | Runs | generate() tok/s | Wall ms (runs) | generate() GPU ms, median step (runs) | mean step | decode() GPU ms (stand-in) | Host gap ms | Gate ms | Cut needed |',
      '|---:|---:|---:|---|---|---:|---:|---:|---:|---:|']
ei = defaultdict(list)
for r in runs:
    if r['engine'] == 'ei':
        ei[r['depth']].append(r)
for depth, g in sorted(ei.items()):
    wall = [1000 / r['generation_tok_s'] for r in g]
    gp50 = [(r.get('generation') or {}).get('gpu_ms_p50') for r in g]
    gmean = [(r.get('generation') or {}).get('gpu_ms_per_token') for r in g]
    dgpu = [r.get('decode_gpu_ms_per_token') for r in g]
    w, u = med(wall), med(gp50)
    gate = 1000 / GATE[depth]
    L.append(f"| {depth} | {len(g)} | {med([r['generation_tok_s'] for r in g]):.2f} | {w:.2f} ({rng(wall)}) | {u:.2f} ({rng(gp50)}) | "
             f"{med(gmean):.2f} | {med(dgpu):.2f} | {w - u:.2f} | {gate:.2f} | {w - gate:.2f} ({(w - gate) / w * 100:.0f}%) |")

L += ['', '## Profiled generate() cycle by label (median over runs, us per step)', '']
for depth, g in sorted(ei.items()):
    per = defaultdict(list)
    for r in g:
        for row in csv.DictReader(open(need(out / r['dir'] / 'generation-profile.csv'))):
            per[row['label']].append(float(row['per_step_us']))
    total = sum(med(v) for v in per.values())
    L += [f'**{depth}** (profiled sum {total / 1e3:.2f} ms per step)', '', '| Label | us/step | Share |', '|---|---:|---:|']
    for label, v in sorted(per.items(), key=lambda kv: -med(kv[1])):
        L.append(f'| {label} | {med(v):.1f} | {med(v) / total * 100:.1f}% |')
    L.append('')

L += ['## Slow steps and the long-prompt request (reported apart from the medians)', '',
      '| Depth | decode() slow steps per run | generate() slow steps per run | Request: first token ms (prompt included) | first 16 gaps ms | last 64 gaps ms | request slow steps |',
      '|---:|---|---|---:|---:|---:|---|']
for depth, g in sorted(ei.items()):
    req = [r.get('request') or {} for r in g]
    L.append(f"| {depth} | {[(r.get('decode') or {}).get('slow_steps') for r in g]} | {[(r.get('generation') or {}).get('slow_steps') for r in g]} | "
             f"{med([q.get('first_token_ms') for q in req]):.0f} | {med([q.get('first16_gap_ms_mean') for q in req]):.2f} | "
             f"{med([q.get('last64_gap_ms_mean') for q in req]):.2f} | {[q.get('slow_steps') for q in req]} |")

L += ['', '## MLX in the same session, and % of floor', '',
      '| Depth | Engine | Runs | Decode tok/s (runs) | Prompt tok/s | Bytes / token | Floor tok/s | % of floor |', '|---:|---|---:|---|---:|---:|---:|---:|']
for depth in sorted({r['depth'] for r in runs}):
    for engine in ('ei', 'mlx'):
        g = [r for r in runs if r['engine'] == engine and r['depth'] == depth]
        if not g:
            continue
        tok = [r.get('generation_tok_s') for r in g]
        floor = BW / BYTES[(engine, depth)]
        L.append(f"| {depth} | {'ExpressoInference (2b head + 3a timing)' if engine == 'ei' else 'MLX 0.32.5 / mlx-lm 0.32.2'} | {len(g)} | "
                 f"{med(tok):.2f} ({rng(tok)}) | {med([r.get('prompt_tok_s') for r in g]):.1f} | {BYTES[(engine, depth)] / 1e9:.3f} GB | "
                 f"{floor:.1f} | {med(tok) / floor * 100:.1f}% |")
L += ['', 'ABBA pairs (EI / MLX tok/s ratio per pair, by order):', '']
for depth in sorted({r['depth'] for r in runs}):
    seq = [r for r in recs if r.get('kind') == 'run' and r['depth'] == depth]
    pairs = [seq[i:i + 2] for i in range(0, len(seq) - 1, 2)]
    ratios = []
    for p in pairs:
        e = next((r for r in p if r['engine'] == 'ei' and not invalid(r)), None)
        m = next((r for r in p if r['engine'] == 'mlx' and not invalid(r)), None)
        if e and m and m.get('generation_tok_s'):
            ratios.append(e['generation_tok_s'] / m['generation_tok_s'])
    L.append(f"- {depth}: {', '.join(f'{x:.3f}' for x in ratios)}; median {med(ratios):.3f}" if ratios else f'- {depth}: no complete pair')

L += ['', f'## Failures: {len(failed)}', '']
L += [f"- {r['dir']}: {'; '.join(invalid(r))}" for r in failed] or ['- none']
(out / 'summary.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
