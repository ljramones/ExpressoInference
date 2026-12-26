"""Summarize a Phase 3 ladder campaign (ladder-campaign.py). Writes OUT/summary.md.

Per depth and arm (medians over rounds): generate() tok/s, wall per token (1000 / tok/s), generate()'s own GPU per token
(median step), host gap (wall - GPU), decode() tok/s, the canary. Each step against its predecessor, paired within a round:
the per-round generate() tok/s ratio and wall ms saved (median and range), and the GPU and gap changes. Apart from the
medians: slow steps (> 105% of the run's median) and the long-prompt request (time to first token, first 16 gaps against
the last 64): the post-prefill transient, tracked (the maintainer, 2026-12-13 11:45).
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

GATE = {4096: 82.0, 32768: 47.5}


def need(p):
    if not p.is_file():
        sys.exit(f'MISSING INPUT: {p}')
    return p


def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


def f(x, nd=2):
    return '-' if x is None else f'{x:.{nd}f}'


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
env = json.loads(need(out / 'environment.json').read_text())
order = [a['name'] for a in env['arms']]
recs = [json.loads(l) for l in open(need(out / 'runs.jsonl'))]
ok = [r for r in recs if r.get('kind') == 'run' and not invalid(r)]
failed = [r for r in recs if invalid(r)]
L = [f'# Phase 3 ladder ({out.name})', '',
     f"Arms in ladder order: {', '.join(f'{a['name']} ({a['arm']} {' '.join(a['flags']) or 'default flags'})' for a in env['arms'])}. "
     f"{env['rounds']} rounds per depth, arms rotated per round; display off; 90 s cool-down; GPU lock. "
     f"{len(ok)} measured runs, {len(failed)} failed.", '']


def gen_gpu(r):
    return (r.get('generation') or {}).get('gpu_ms_p50')


for depth in env['depths']:
    by = defaultdict(list)
    for r in ok:
        if r['depth'] == depth:
            by[r['arm_name']].append(r)
    L += [f'## {depth}', '', '| Arm | Runs | generate() tok/s | Wall ms | generate() GPU ms | Host gap ms | decode() tok/s | Canary us | To the gate (wall ms) |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in order:
        g = by.get(name, [])
        if not g:
            L.append(f'| {name} | 0 | | | | | | | |')
            continue
        wall = med([1000 / r['generation_tok_s'] for r in g])
        gpu = med([gen_gpu(r) for r in g])
        can = med([next(iter((r.get('canary_us') or {}).values()), None) for r in g])
        L.append(f"| {name} | {len(g)} | {f(med([r['generation_tok_s'] for r in g]))} | {f(wall)} | {f(gpu)} | {f(wall - gpu if gpu else None)} | "
                 f"{f(med([r.get('decode_tok_s') for r in g]))} | {f(can, 0)} | {f(wall - 1000 / GATE[depth])} |")
    L += ['', 'Each step against its predecessor, paired within each round:', '',
          '| Step | Pairs | generate() tok/s ratio, median (range) | Wall ms saved, median (range) | GPU ms change | Gap ms change |', '|---|---:|---|---|---:|---:|']
    rounds = defaultdict(dict)
    for r in ok:
        if r['depth'] == depth:
            rounds[r['round']][r['arm_name']] = r
    for prev, cur in zip(order, order[1:]):
        ratios, saved, dgpu, dgap = [], [], [], []
        for rr in rounds.values():
            if prev in rr and cur in rr:
                a, b = rr[prev], rr[cur]
                ratios.append(b['generation_tok_s'] / a['generation_tok_s'])
                wa, wb = 1000 / a['generation_tok_s'], 1000 / b['generation_tok_s']
                saved.append(wa - wb)
                if gen_gpu(a) and gen_gpu(b):
                    dgpu.append(gen_gpu(b) - gen_gpu(a))
                    dgap.append((wb - gen_gpu(b)) - (wa - gen_gpu(a)))
        if ratios:
            L.append(f"| {prev} → {cur} | {len(ratios)} | {med(ratios):.4f} ({min(ratios):.4f}-{max(ratios):.4f}) | "
                     f"{med(saved):.3f} ({min(saved):.3f}-{max(saved):.3f}) | {f(med(dgpu), 3)} | {f(med(dgap), 3)} |")
    L += ['', 'Apart from the medians: slow steps per run, and the long-prompt request (the post-prefill transient):', '',
          '| Arm | decode() slow steps | generate() slow steps | Request first token ms | first 16 gaps ms | last 64 gaps ms | Request slow steps |',
          '|---|---|---|---:|---:|---:|---|']
    for name in order:
        g = by.get(name, [])
        req = [r.get('request') or {} for r in g]
        L.append(f"| {name} | {[(r.get('decode') or {}).get('slow_steps') for r in g]} | {[(r.get('generation') or {}).get('slow_steps') for r in g]} | "
                 f"{f(med([q.get('first_token_ms') for q in req]), 0)} | {f(med([q.get('first16_gap_ms_mean') for q in req]))} | "
                 f"{f(med([q.get('last64_gap_ms_mean') for q in req]))} | {[q.get('slow_steps') for q in req]} |")
    L += ['', 'Profiled generate() cycle, us per step by label (median over runs), largest first:', '']
    per = {name: defaultdict(list) for name in order}
    for name in order:
        for r in by.get(name, []):
            p = out / r['dir'] / 'generation-profile.csv'
            if p.is_file():
                for row in csv.DictReader(open(p)):
                    per[name][row['label']].append(float(row['per_step_us']))
    labels = sorted({l for name in order for l in per[name]}, key=lambda l: -(med(per[order[0]].get(l, [])) or med(per[order[-1]].get(l, [])) or 0))
    L += ['| Label | ' + ' | '.join(order) + ' |', '|---|' + '---:|' * len(order)]
    for l in labels:
        L.append(f'| {l} | ' + ' | '.join(f(med(per[name].get(l, [])), 1) for name in order) + ' |')
    L.append('')
L += [f'## Failures: {len(failed)}', '']
L += [f"- {r['dir']}: {'; '.join(invalid(r))}" for r in failed] or ['- none']
(out / 'summary.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
