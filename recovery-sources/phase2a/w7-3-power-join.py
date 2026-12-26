#!/usr/bin/env python3
"""Join W7-3's runs to the machine's power state (Larry, 2026-12-12: log power state per pair; tests whether the 32K
two-state flip is a power-state effect).

Per run: display on/off over the run's span (display events from `pmset -g log`, saved to the campaign directory as
display-events.txt, with the hand annotations in power-annotations.txt), whether a system-sleep-preventing wake assertion
was held (caffeinate assertion records from the same log, plus the sidecar power-state.log where it covers the run), power
mode, AC and thermal limits from the sidecar. The flip state is w7-3-step.py's rule with the summary's fast levels.

Usage: w7-3-power-join.py CAMPAIGN_DIR   (writes CAMPAIGN_DIR/power-join.md; a missing input is a hard error)
"""
import datetime as dt
import importlib.util
import json
import os
import re
import sys
from collections import Counter

d = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))


def need(path):
    if not os.path.isfile(path):
        sys.exit(f'MISSING INPUT: {path}')
    return path


spec = importlib.util.spec_from_file_location('w73', need(os.path.join(here, 'w7-3-step.py')))
w73 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w73)

runs = json.load(open(need(os.path.join(d, 'runs.json'))))
day = runs['every_run'][0]['started'][:10]


def at(hms):
    return dt.datetime.fromisoformat(f'{day}T{hms}')


# display events: "YYYY-MM-DD HH:MM:SS -0500 Notification  Display is turned on|off"
display = []
for line in open(need(os.path.join(d, 'display-events.txt'))):
    m = re.match(r'(\S+) (\S+) \S+ +Notification\s+Display is turned (on|off)', line)
    if m and m.group(1) == day:
        display.append((at(m.group(2)), m.group(3)))
display.sort()
notes = {}
for line in open(need(os.path.join(d, 'power-annotations.txt'))):
    m = re.match(r'(\d\d:\d\d:\d\d) display (on|off): (.*)', line.strip())
    if m:
        notes[at(m.group(1))] = m.group(3)
unannotated = [t for t, _ in display if t not in notes]

# wake assertion spans: caffeinate PIDs, from creation (log time minus held duration) to release
holds = []
for line in open(need(os.path.join(d, 'wake-assertions.txt'))):
    m = re.match(r'(\S+) (\S+) \S+ +Assertions\s+PID (\d+)\(caffeinate\) (\w+) +PreventUserIdleSystemSleep .*? (\d\d):(\d\d):(\d\d) ', line)
    if m and m.group(1) == day:
        t = at(m.group(2))
        start = t - dt.timedelta(hours=int(m.group(5)), minutes=int(m.group(6)), seconds=int(m.group(7)))
        end = t if m.group(4) in ('ClientDied', 'Released') else None
        holds.append((int(m.group(3)), start, end))
spans = {}
for pid, start, end in holds:
    s, e = spans.get(pid, (start, None))
    spans[pid] = (min(s, start), end or e)

sidecar = []
for line in open(need(os.path.join(d, 'power-state.log'))):
    if line.startswith('#'):
        continue
    f = line.split()
    kv = dict(x.split('=', 1) for x in f[1:] if '=' in x)
    sidecar.append((at(f[0]), kv))


def display_during(t0, t1):
    state = None
    for t, s in display:
        if t <= t0:
            state = s
    changes = [(t, s) for t, s in display if t0 < t < t1]
    label = state or '?'
    for t, s in changes:
        label += f'->{s} {t:%H:%M:%S}'
    return label


def wake_during(t0, t1):
    held = [pid for pid, (s, e) in spans.items() if s <= t0 and (e is None or e >= t1)]
    return ','.join(map(str, sorted(held))) or 'NONE'


def sidecar_during(t0, t1):
    rows = [kv for t, kv in sidecar if t0 - dt.timedelta(seconds=20) <= t <= t1]
    if not rows:
        return 'not running'
    vals = lambda k: '/'.join(sorted({r.get(k, '?') for r in rows}))
    ok = all(r.get('wake_assertion') == '1' for r in rows)
    return f"assert={'held' if ok else 'GAP'} {vals('powermode')} {vals('power')} thermal={vals('thermal')}"


by_depth = {}
for r in runs['every_run']:
    by_depth.setdefault(r['depth'], []).append(r)
paired = {(r['arm'], r['depth'], r['slot']) for r in runs['every_run'] if not r['slot'].startswith('w')}

out = [f'# W7-3 power-state join ({os.path.basename(d.rstrip("/"))})', '',
       'Display on/off over each run (pmset -g log); wake assertion = caffeinate PIDs holding PreventUserIdleSystemSleep '
       'for the whole run; sidecar = power-state.log (started 15:57:50). Flip state is w7-3-step.py\'s rule.', '',
       '## Display events', '']
for t, s in display:
    out.append(f'- {t:%H:%M:%S} display {s}: {notes.get(t, "UNANNOTATED")}')
out.append('')
summary = Counter()
for depth, rs in sorted(by_depth.items()):
    levels = w73.fast_levels(runs['every_run'])   # as w7-3-summarize.py: every run
    out += [f'## {depth} tokens', '',
            '| Run | Started | Arm | Slot | Flip | Display | Wake assertion (PIDs) | Sidecar |', '|---|---|---|---|---|---|---|---|']
    for r in sorted(rs, key=lambda x: x['started']):
        t0 = dt.datetime.fromisoformat(r['started']).replace(tzinfo=None)
        t1 = t0 + dt.timedelta(seconds=r['seconds'])
        st, detail = w73.flip_state(r, levels)
        disp = display_during(t0, t1)
        out.append(f"| {r['dir']} | {t0:%H:%M:%S} | {r['arm']} | {r['slot']} | {st} ({detail}) | {disp} | "
                   f"{wake_during(t0, t1)} | {sidecar_during(t0, t1)} |")
        summary[(depth, r['arm'], disp if '->' not in disp else 'changed', st)] += 1
    out.append('')
out += ['## Flip state by display state (every run)', '', '| Depth | Arm | Display | F | S | M |', '|---|---|---|---:|---:|---:|']
for key in sorted({k[:3] for k in summary}):
    out.append(f'| {key[0]} | {key[1]} | {key[2]} | ' + ' | '.join(str(summary[key + (s,)]) for s in 'FSM') + ' |')
if unannotated:
    out += ['', 'Unannotated display events: ' + ', '.join(f'{t:%H:%M:%S}' for t in unannotated)]
open(os.path.join(d, 'power-join.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
