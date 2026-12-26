"""Summarize probe-16k (Larry, 2026-12-13 10:05). Writes OUT/summary.md.

Slow step: an unprofiled decode step whose GPU time is > 105% of that run's median unprofiled step (the overnight
summary's rule). A burst: consecutive slow unprofiled steps within one cycle (in mixed cycles, one profiled step between
two unprofiled ones doesn't break it). For each burst: cycle, kind, first position, key count (position + 1), time into
the process. A profiled step is "in a burst" when the unprofiled steps on both sides are slow, "outside" when both are
fast; the canary (qgemm.skinny.q#k.down) and every kernel are compared in against outside. generate(): a gap > 105% of
the run's median gap is slow; bursts the same way, with their key counts.

Larry's rule: bursts start at the same key count in every run -> our code (fix before closing 2b); random positions with
the canary slow during bursts -> a clock state (close the row with the exception; track in Phase 3).

usage: probe-16k-summarize.py OUT
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def need(p):
    if not p.is_file():
        sys.exit(f'MISSING INPUT: {p}')
    return p


def bursts(rows, slow_of, key):
    """rows in order with (cycle, ...); returns lists of consecutive slow rows per cycle."""
    out, cur, last_cycle = [], [], None
    for r in rows:
        if r['cycle'] != last_cycle and cur:
            out.append(cur); cur = []
        last_cycle = r['cycle']
        if slow_of(r):
            cur.append(r)
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


out = Path(sys.argv[1])
recs = [json.loads(l) for l in open(need(out / 'runs.jsonl'))]
L = [f'# Phase 2b 16K probe ({out.name})', '',
     'Slow step: unprofiled decode GPU time > 105% of the run\'s median unprofiled step. Bursts: consecutive slow steps in a '
     'cycle. Keys = position + 1. Plain cycles 1-4 are BenchRun\'s decode; mixed cycles 5-10 profile every odd step.', '',
     '| Run | Depth | Started | Exit | Median GPU ms (unprofiled) | Slow steps (plain / mixed) | Bursts | Burst starts: cycle@keys (s into run) | Slow gen tokens | Gen burst starts (keys) |',
     '|---:|---:|---|---:|---:|---|---:|---|---:|---|']
canary_in, canary_out = [], []
kern_in, kern_out = defaultdict(list), defaultdict(list)
starts_by_depth = defaultdict(list)
failures = []
for r in recs:
    if r.get('exit') != 0 or not r.get('complete'):
        failures.append(r)
        L.append(f"| {r['n']} | {r['depth']} | {r.get('started', '-')} | {r.get('exit')} | - | - | - | {r.get('failed', 'incomplete')} | - | - |")
        continue
    d = out / r['dir']
    steps = list(csv.DictReader(open(need(d / 'steps.csv'))))
    for s in steps:
        for k in ('cycle', 'position', 'keys', 'profiled', 'gpu_ns', 'canary_ns', 'wall_ns'):
            s[k] = int(s[k])
        s['t_ms'] = float(s['t_ms'])
    unprof = [s for s in steps if not s['profiled']]
    med = statistics.median(s['gpu_ns'] for s in unprof)
    slow = lambda s: s['gpu_ns'] > 1.05 * med
    bl = bursts(unprof, slow, 'position')
    sp = sum(1 for s in unprof if s['kind'] == 'plain' and slow(s))
    sm = sum(1 for s in unprof if s['kind'] == 'mixed' and slow(s))
    starts = [(b[0]['cycle'], b[0]['keys'], b[0]['t_ms'] / 1e3) for b in bl]
    starts_by_depth[r['depth']].append([k for _, k, _ in starts])
    # profiled steps in / outside bursts
    by_pos = {(s['cycle'], s['position']): s for s in steps}
    kernels = defaultdict(dict)
    for row in csv.DictReader(open(need(d / 'kernels.csv'))):
        kernels[(int(row['cycle']), int(row['position']))][row['label']] = int(row['ns'])
    for s in steps:
        if not s['profiled']:
            continue
        a, b = by_pos.get((s['cycle'], s['position'] - 1)), by_pos.get((s['cycle'], s['position'] + 1))
        if not a or not b:
            continue
        side = 'in' if slow(a) and slow(b) else ('out' if not slow(a) and not slow(b) else None)
        if side is None:
            continue
        (canary_in if side == 'in' else canary_out).append(s['canary_ns'] / 1e3)
        for label, ns in kernels[(s['cycle'], s['position'])].items():
            (kern_in if side == 'in' else kern_out)[label].append(ns / 1e3)
    gen_txt, gen_slow = '-', '-'
    gp = d / 'generation.csv'
    if gp.is_file():
        g = list(csv.DictReader(open(gp)))
        for x in g:
            x['cycle'] = int(x['cycle']); x['keys'] = int(x['keys']); x['gap_ns'] = int(x['gap_ns'])
        gm = statistics.median(x['gap_ns'] for x in g)
        gb = bursts(g, lambda x: x['gap_ns'] > 1.05 * gm, 'keys')
        gen_slow = sum(len(b) for b in gb)
        gen_txt = ', '.join(f"{b[0]['cycle']}@{b[0]['keys']}" for b in gb) or 'none'
    L.append(f"| {r['n']} | {r['depth']} | {r['started']} | 0 | {med / 1e6:.3f} | {sp} / {sm} | {len(bl)} | "
             f"{', '.join(f'{c}@{k} ({t:.0f} s)' for c, k, t in starts) or 'none'} | {gen_slow} | {gen_txt} |")

L += ['', '## Canary and kernels: profiled steps inside bursts against outside', '']
if canary_in:
    ci, co = statistics.median(canary_in), statistics.median(canary_out)
    L += [f'Canary (qgemm.skinny.q#k.down, us per step): inside {ci:.0f} (n {len(canary_in)}), outside {co:.0f} (n {len(canary_out)}), '
          f'ratio {ci / co:.3f}.', '', '| Kernel | Outside us/step | Inside us/step | Ratio |', '|---|---:|---:|---:|']
    for label in sorted(kern_out, key=lambda l: -statistics.median(kern_out[l])):
        if kern_in.get(label):
            o, i = statistics.median(kern_out[label]), statistics.median(kern_in[label])
            L.append(f'| {label} | {o:.1f} | {i:.1f} | {i / o:.3f} |')
else:
    L.append(f'No profiled step fell inside a burst (outside: n {len(canary_out)}).')

L += ['', '## Key counts at burst starts, by depth', '']
for depth, runs in sorted(starts_by_depth.items()):
    L.append(f'- {depth}: ' + '; '.join(f'run {i + 1}: {ks or "no bursts"}' for i, ks in enumerate(runs)))
L += ['', f'## Failures recorded: {len(failures)}', '']
L += [f"- run {r['n']} ({r['depth']}): {r.get('failed', 'exit ' + str(r.get('exit')))}" for r in failures] or ['- none']
(out / 'summary.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
