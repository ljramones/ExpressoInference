#!/usr/bin/env python3
"""Summarize overnight.py's runs (Phase 2b, 2026-12-12): flip state per run (w7-3-step.py's rule), the actual display
state from `pmset -g log` (not the block's intent), memory pressure, swap and background CPU per run, stability of
generate() at 32K, and the growth pause. Writes OUT/summary.md. A missing input is a hard error.

usage: overnight-summarize.py OUT
"""
import datetime as dt
import importlib.util
import json
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('w73', HERE.parent / 'phase2a' / 'w7-3-step.py')
w73 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w73)

out = Path(sys.argv[1])
src = out / 'runs.jsonl'
if not src.is_file():
    sys.exit(f'MISSING INPUT: {src}')
recs = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
runs = [r for r in recs if r.get('kind') in ('run', 'primer')]
growth = [r for r in recs if r.get('kind') == 'growth']
if not runs:
    sys.exit('no runs recorded')

# display events from the power log, saved next to the runs so the summary can be rebuilt later
events_file = out / 'display-events.txt'
if not events_file.is_file():
    events_file.write_text('\n'.join(l for l in subprocess.run(['pmset', '-g', 'log'], capture_output=True, text=True).stdout.splitlines()
                                      if 'Display is turned' in l) + '\n')
events = []
for l in events_file.read_text().splitlines():
    m = re.match(r'(\S+ \S+) \S+ +Notification\s+Display is turned (on|off)', l)
    if m:
        events.append((dt.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S'), m.group(2)))
events.sort()


def display(t0, t1):
    state = None
    for t, s in events:
        if t <= t0:
            state = s
    changes = [s for t, s in events if t0 < t < t1]
    return (state or '?') if not changes else 'changed'


levels = w73.fast_levels(runs)
JAVA = re.compile(r'\bjava\b|BenchRun|with-benchmark-lock|caffeinate|\btop\b', re.I)


def background(r):
    """Mean over the run's samples of the CPU % of processes other than the run itself (java, its lock, top)."""
    per = []
    names = Counter()
    for s in r.get('samples') or []:
        tot = 0.0
        for row in s.get('top') or []:
            parts = row.split(' ', 3)
            if len(parts) < 4 or JAVA.search(parts[3]):
                continue
            try:
                cpu = float(parts[1])
            except ValueError:
                continue
            tot += cpu
            if cpu >= 5:
                names[parts[3].split('/')[-1][:28]] += 1
        per.append(tot)
    return (statistics.mean(per) if per else None), names


rows = []
for r in runs:
    t0 = dt.datetime.fromisoformat(r['started']).replace(tzinfo=None)
    t1 = t0 + dt.timedelta(seconds=r['seconds'])
    st, detail = w73.flip_state(r, levels)
    bg, names = background(r)
    sm = r.get('samples') or []
    rows.append(dict(r=r, state=st, detail=detail, display=display(t0, t1), bg=bg, names=names,
                     free=min((s.get('memorystatus_level') for s in sm if isinstance(s.get('memorystatus_level'), int)), default=None),
                     pressure=max((s.get('memorystatus_vm_pressure_level') for s in sm if isinstance(s.get('memorystatus_vm_pressure_level'), int)), default=None),
                     swap=max((s.get('swap_used_mb') or 0 for s in sm), default=None),
                     valid=r['exit'] == 0 and r['power_ok'] and not r['ci_during_run'] and not r['sleep_events']))

fmt = lambda v, p=2: '-' if v is None else f'{v:.{p}f}'
lv = levels.get((w73.ARMS[1], 32768), {})
L = [f'# Phase 2b overnight ({out.name})', '',
     f"Runs: {sum(1 for x in rows if x['r']['kind'] == 'run')} (+ primer); fast levels (best of every run): decode {fmt(lv.get('decode'))}, "
     f"generate() {fmt(lv.get('generation'))}, canary {fmt(lv.get('canary'), 0)} us. Flip rule: w7-3-step.py (97% / 105.5%).", '',
     '## Growth pause (KvGrowthPauseProbe, Metal)', '']
for g in growth:
    L.append(f"- {g['label']} ({g['started']}, exit {g['exit']}, ran {g['ran']}, CI during {g['ci_during']}, sleep {bool(g['sleep_events'])}):")
    L += [f'  - {x}' for x in g['report']]
L += ['', '## By actual display state (valid runs, primer excluded)', '',
      '| Display | Runs | F | S | M | generate() median | range | spread | decode median | prompt median | background CPU % (mean) |',
      '|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|']
groups = defaultdict(list)
for x in rows:
    if x['r']['kind'] == 'run' and x['valid']:
        groups[x['display']].append(x)
        groups['all'].append(x)
for key in ['on', 'off', 'changed', '?', 'all']:
    g = groups.get(key)
    if not g:
        continue
    gen = [x['r']['generation_tok_s'] for x in g if x['r'].get('generation_tok_s')]
    dec = [x['r']['decode_tok_s'] for x in g if x['r'].get('decode_tok_s')]
    pr = [x['r']['prompt_tok_s'] for x in g if x['r'].get('prompt_tok_s')]
    c = Counter(x['state'] for x in g)
    bgs = [x['bg'] for x in g if x['bg'] is not None]
    med = statistics.median(gen) if gen else None
    L.append(f"| {key} | {len(g)} | {c['F']} | {c['S']} | {c['M']} | {fmt(med)} | {fmt(min(gen)) if gen else '-'}–{fmt(max(gen)) if gen else '-'} | "
             f"{fmt((max(gen) - min(gen)) / med * 100 if gen else None)}% | {fmt(statistics.median(dec) if dec else None)} | "
             f"{fmt(statistics.median(pr) if pr else None, 1)} | {fmt(statistics.mean(bgs) if bgs else None, 1)} |")
# Long-context stability (2b criterion, Larry 2026-12-12 20:10): within each display state, the state's blocks in time
# order split into an earlier and a later set; the sets' generate() medians must reproduce within the protocol's
# tolerance (1% with >= 12 runs per set, 1.6% with >= 5). States are compared only for the power hypothesis.
L += ['', '## Long-context stability within each display state (two sets per state)', '',
      '| Intent | Set | Blocks | Runs | generate() median | decode() median | Sets differ by | Tolerance | Verdict |',
      '|---|---|---|---:|---:|---:|---:|---:|---|']
for state in ('on', 'off'):
    vr = [x for x in rows if x['r']['kind'] == 'run' and x['valid'] and x['r']['display'] == state]
    blocks = sorted({x['r']['block'] for x in vr})
    if len(blocks) < 2:
        L.append(f'| {state} | - | {blocks} | {len(vr)} | - | - | - | - | fewer than two blocks: not judged |')
        continue
    half = len(blocks) // 2
    sets = [[x for x in vr if x['r']['block'] in blocks[:half]], [x for x in vr if x['r']['block'] in blocks[half:]]]
    meds = []
    for k, g in enumerate(sets):
        gen = [x['r']['generation_tok_s'] for x in g if x['r'].get('generation_tok_s')]
        dec = [x['r']['decode_tok_s'] for x in g if x['r'].get('decode_tok_s')]
        meds.append(statistics.median(gen) if gen else None)
        L.append(f"| {state} | {'AB'[k]} | {(blocks[:half], blocks[half:])[k]} | {len(g)} | {fmt(meds[-1])} | "
                 f"{fmt(statistics.median(dec) if dec else None)} | | | |")
    n = min(len(sets[0]), len(sets[1]))
    tol = 1.0 if n >= 12 else 1.6 if n >= 5 else None
    diff = abs(meds[0] / meds[1] - 1) * 100 if all(meds) else None
    verdict = '-' if tol is None or diff is None else ('reproduces' if diff <= tol else 'DOES NOT reproduce')
    L.append(f"| {state} | A vs B | | {n} per set | | | {fmt(diff)}% | {tol if tol else '-'}% | {verdict} |")
on = [x['r']['generation_tok_s'] for x in rows if x['r']['kind'] == 'run' and x['valid'] and x['r']['display'] == 'on' and x['r'].get('generation_tok_s')]
off = [x['r']['generation_tok_s'] for x in rows if x['r']['kind'] == 'run' and x['valid'] and x['r']['display'] == 'off' and x['r'].get('generation_tok_s')]
if on and off:
    L += ['', f"Power hypothesis (between states): display-on generate() median {statistics.median(on):.2f} ({len(on)} runs) against "
              f"display-off {statistics.median(off):.2f} ({len(off)} runs), ratio {statistics.median(on) / statistics.median(off):.4f}. "
              f"Flip states by actual display are in the table above."]
L += ['', '## Background load against flip state (valid runs)', '']
for st in 'FSM':
    bgs = [x['bg'] for x in groups.get('all', []) if x['state'] == st and x['bg'] is not None]
    names = Counter()
    for x in groups.get('all', []):
        if x['state'] == st:
            names.update(x['names'])
    if bgs:
        L.append(f"- {st}: {len(bgs)} runs, background CPU mean {statistics.mean(bgs):.1f}% (max {max(bgs):.1f}); "
                 f"processes >= 5% most often: {', '.join(f'{n} ({c})' for n, c in names.most_common(5))}")
L += ['', '## Every run', '',
      '| # | Kind | Block | Intent | Display | Started | Prompt | Decode | generate() | Flip | Free % min | Pressure max | Swap MB | Background % | Valid |',
      '|---:|---|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|']
for x in rows:
    r = x['r']
    L.append(f"| {r['n']} | {r['kind']} | {r['block']} | {r['display']} | {x['display']} | {r['started'][11:19]} | {fmt(r.get('prompt_tok_s'), 1)} | "
             f"{fmt(r.get('decode_tok_s'))} | {fmt(r.get('generation_tok_s'))} | {x['state']} ({x['detail']}) | {x['free']} | {x['pressure']} | "
             f"{fmt(x['swap'], 0)} | {fmt(x['bg'], 1)} | {'yes' if x['valid'] else 'NO'} |")
base = [r for r in recs if r.get('kind') in ('baseline', 'baseline-warmup')]
if base:
    blv = w73.fast_levels(base)
    L += ['', '## Phase 3 baselines on the 2b head (display off; warm-up run excluded)', '',
          '| Depth | Runs | decode() median (range, spread) | generate() median (range, spread) | prompt median | TTFT median s | Flip states | Valid |',
          '|---:|---:|---|---|---:|---:|---|---|']
    for depth in (4096, 32768):
        g = [r for r in base if r['kind'] == 'baseline' and r['depth'] == depth]
        if not g:
            continue
        def stat(key):
            v = [r[key] for r in g if r.get(key)]
            if not v:
                return '-'
            m = statistics.median(v)
            return f"{m:.2f} ({min(v):.2f}-{max(v):.2f}, {(max(v) - min(v)) / m * 100:.2f}%)"
        pr = [r['prompt_tok_s'] for r in g if r.get('prompt_tok_s')]
        tt = [r['prompt_wall_ms'] / 1e3 for r in g if r.get('prompt_wall_ms')]
        states = Counter(w73.flip_state(r, blv)[0] for r in g)
        valid = sum(1 for r in g if r['exit'] == 0 and r['power_ok'] and not r['ci_during_run'] and not r['sleep_events'])
        L.append(f"| {depth} | {len(g)} | {stat('decode_tok_s')} | {stat('generation_tok_s')} | {fmt(statistics.median(pr) if pr else None, 1)} | "
                 f"{fmt(statistics.median(tt) if tt else None, 1)} | {dict(states)} | {valid}/{len(g)} |")
    # Design note 1R's split (Larry 20:15): wall per token through generate(), unprofiled GPU per token of the decode() steps
    # in the same processes (generate()'s own per-step GPU time isn't recorded yet; decode()'s stands in), and the gap.
    L += ['', 'Wall / GPU / host gap per token (design note 1R). Wall: 1000 / generate() tok/s per run. GPU: unprofiled, '
          'command-buffer start to end, of the decode() steps in the same run (stand-in for generate()\'s own). Gap: wall - GPU. '
          'Medians of the runs.', '',
          '| Depth | Wall through generate() ms (runs) | GPU ms (runs) | Host gap ms | Gate tok/s | Gate ms | Cut needed (wall) |',
          '|---:|---|---|---:|---:|---:|---:|']
    for depth, gate in ((4096, 82.0), (32768, 47.5)):
        g = [r for r in base if r['kind'] == 'baseline' and r['depth'] == depth and r.get('generation_tok_s') and r.get('decode_gpu_ms_per_token')]
        if not g:
            continue
        wall = [1000 / r['generation_tok_s'] for r in g]
        gpu = [r['decode_gpu_ms_per_token'] for r in g]
        w, u = statistics.median(wall), statistics.median(gpu)
        L.append(f"| {depth} | {w:.2f} ({min(wall):.2f}-{max(wall):.2f}) | {u:.2f} ({min(gpu):.2f}-{max(gpu):.2f}) | {w - u:.2f} | "
                 f"{gate:g} | {1000 / gate:.2f} | {w - 1000 / gate:.2f} ({(w - 1000 / gate) / w * 100:.0f}%) |")
sweep = [r for r in recs if r.get('kind') == 'sweep']
if sweep:
    import csv
    L += ['', '## Decode depth sweep on the 2b head (display off; medians of the rounds)', '',
          'Fit: GPU ms/token = a + b * depth (least squares on the per-depth medians); the criterion is every depth within 2% of the fit. '
          'KV read rate: C2.4 reads 32 layers x 2 (K, V) x 8 KV heads x depth x 128 x 2 bytes per step, over attention.decode\'s profiled time.', '',
          'Diagnostic columns, not part of the criterion: the per-step median GPU time (median of the runs), and the slow steps '
          '(GPU time > 105% of that run\'s per-step median) in each run.', '',
          '| Depth | Runs | decode() tok/s | generate() tok/s | GPU ms/token | Fit ms | Residual | attention.decode us/step | KV read GB/s | GPU ms/step, median | Slow steps per run |',
          '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']

    def step_gpu(r):
        f = out / r['dir'] / 'steps.csv'
        if not f.is_file():
            sys.exit(f'MISSING INPUT: {f}')
        g = [int(row['gpu_ns']) / 1e6 for row in csv.DictReader(open(f))]
        m = statistics.median(g)
        return m, sum(1 for x in g if x > m * 1.05)
    by = defaultdict(list)
    for r in sweep:
        if r['exit'] == 0:
            by[r['depth']].append(r)
    pts = []
    rows_out = []
    for depth in sorted(by):
        g = by[depth]
        ms = statistics.median(r['decode_gpu_ms_per_token'] for r in g if r.get('decode_gpu_ms_per_token'))
        att = []
        for r in g:
            f = out / r['dir'] / 'dispatch-profile.csv'
            if not f.is_file():
                sys.exit(f'MISSING INPUT: {f}')
            for row in csv.DictReader(open(f)):
                if row['label'].startswith('attention.decode'):
                    att.append(float(row['per_step_us']))
        a_us = statistics.median(att) if att else None
        pts.append((depth, ms))
        rows_out.append((depth, g, ms, a_us))
    n = len(pts)
    if n >= 2:
        mx = sum(d for d, _ in pts) / n; my = sum(m for _, m in pts) / n
        bb = sum((d - mx) * (m - my) for d, m in pts) / sum((d - mx) ** 2 for d, _ in pts)
        aa = my - bb * mx
    worst = 0
    for depth, g, ms, a_us in rows_out:
        fit = aa + bb * depth if n >= 2 else None
        res = (ms / fit - 1) * 100 if fit else None
        worst = max(worst, abs(res or 0))
        kv = depth * 32 * 2 * 8 * 128 * 2 / (a_us * 1e-6) / 1e9 if a_us else None
        sg = [step_gpu(r) for r in g]
        L.append(f"| {depth} | {len(g)} | {fmt(statistics.median(r['decode_tok_s'] for r in g))} | "
                 f"{fmt(statistics.median(r['generation_tok_s'] for r in g if r.get('generation_tok_s')))} | {ms:.3f} | {fmt(fit, 3)} | "
                 f"{fmt(res)}% | {fmt(a_us, 1)} | {fmt(kv, 0)} | {statistics.median(m for m, _ in sg):.3f} | {[k for _, k in sg]} |")
    if n >= 2:
        L += ['', f"Fit: {aa:.3f} ms + {bb * 1024:.4f} ms per 1,024 tokens; worst residual {worst:.2f}% -> {'within' if worst <= 2 else 'OUTSIDE'} 2%."]
failed = [r for r in recs if r.get('failed')]
L += ['', f'## Failures recorded (not retried; Larry 20:20): {len(failed)}', '']
L += [f"- {r.get('kind')} #{r.get('n', '-')} {r.get('label', '')} at {r.get('started')}: {r['failed']}" for r in failed] or ['- none']
(out / 'summary.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L[:40]))
