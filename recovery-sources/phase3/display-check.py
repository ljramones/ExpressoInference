"""Display state per run (the maintainer's protocol: display off for every timing run; 2026-12-13).

Reads a campaign's runs.jsonl (each run's start time and duration) and `pmset -g log`'s "Display is turned on/off"
events, and reports for each run whether the display was on at any moment of it, and for how many seconds. The campaign
drivers turn the display off at each run's start (pmset displaysleepnow); any input wakes it again.
Usage: display-check.py CAMPAIGN_DIR (the directory holding runs.jsonl). Writes CAMPAIGN_DIR/display-check.md.
"""
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

out = Path(sys.argv[1])
runs_file = out / 'runs.jsonl'
if not runs_file.is_file():
    sys.exit(f'MISSING INPUT: {runs_file}')
runs = [json.loads(l) for l in open(runs_file)]
# Guards fail closed (2026-12-14): an unreadable power log, a log without display events, a run whose start precedes the
# log's display history, or a measured run without a start time is 'unknown', and unknown counts as display on.
p = subprocess.run(['pmset', '-g', 'log'], capture_output=True, text=True)
if p.returncode != 0 or not p.stdout.strip():
    sys.exit(f'pmset -g log failed (exit {p.returncode}): no display check')
log = p.stdout
events = []   # (time, on)
for line in log.splitlines():
    m = re.match(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ([+-]\d{4}) Notification\s+Display is turned (on|off)', line)
    if m:
        events.append((datetime.strptime(m.group(1) + ' ' + m.group(2), '%Y-%m-%d %H:%M:%S %z'), m.group(3) == 'on'))
events.sort()
if not events:
    sys.exit('pmset -g log has no "Display is turned on/off" events: no display check')


def on_seconds(start, end):
    """Seconds of [start, end) with the display on, from the event stream."""
    state = None
    for t, on in events:
        if t <= start:
            state = on
    total, t0, cur = 0.0, start, state
    for t, on in events:
        if start < t < end:
            if cur:
                total += (t - t0).total_seconds()
            t0, cur = t, on
    if cur:
        total += (end - t0).total_seconds()
    return total, state


L = [f'# Display state per run ({out.name})', '',
     'From `pmset -g log` display events. A run counts as display-on if the display was on for more than 2 s of it '
     '(the driver turns it off at the run start; it takes about a second).', '',
     '| n | kind | arm | depth | start | seconds | display on (s) | verdict |', '|---:|---|---|---:|---|---:|---:|---|']
bad = 0
for r in runs:
    if not r.get('started') or r.get('seconds') is None:
        if r.get('kind') == 'run' and r.get('exit') == 0:   # a measured run that can't be placed: unknown, counted
            bad += 1
            L.append(f"| {r.get('n')} | {r.get('kind')} | {r.get('arm_name', r.get('engine', ''))} | {r.get('depth')} | ? | ? | ? | unknown (no start time) |")
        continue
    start = datetime.strptime(r['started'], '%Y-%m-%dT%H:%M:%S%z')
    end = start + timedelta(seconds=max(float(r['seconds']), 1.0))   # a run rounded to 0 s still has a start state
    secs, state = on_seconds(start, end)
    verdict = 'display on' if secs > 2 else 'off' if state is not None else 'unknown (start precedes the log)'
    if verdict != 'off' and r.get('kind') == 'run':
        bad += 1
    L.append(f"| {r.get('n')} | {r.get('kind')} | {r.get('arm_name', r.get('engine', ''))} | {r.get('depth')} | "
             f"{start.strftime('%H:%M:%S')} | {float(r['seconds']):.0f} | {secs:.0f} | {verdict} |")
L += ['', f'Measured runs with the display on: {bad} of {sum(1 for r in runs if r.get("kind") == "run")}.']
(out / 'display-check.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L[-1:]))
sys.exit(1 if bad else 0)   # the exit status is the verdict too (2026-12-14)
