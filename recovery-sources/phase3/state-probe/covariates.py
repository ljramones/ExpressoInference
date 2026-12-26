"""Phase 3 slow-state probe covariates (the maintainer, 2026-12-14 12:00/12:30): one snapshot per request, appended as a
JSON line. StateProbe starts it at each cell's start, in the background, before the cell's prefix cycles, so its CPU cost
(top's 1 s sample) lands on the prefix and not on the request. campaign.py takes one before each llama.cpp/MLX process.

Fields: epoch ms and local time; NSProcessInfo.thermalState (thermalstate: 0 nominal, 1 fair, 2 serious, 3 critical) and
low-power mode; `pmset -g therm` (thermal/performance warning levels, CPU speed and scheduler limits); power mode and AC;
load averages; memory status level, VM pressure level and swap used; active CI runner workers
(`/usr/bin/pgrep -f 'bin/Runner[.]Worker'`); the top 8 processes by CPU (`top -l 2`'s second, instantaneous sample, as the
campaign drivers' samples field).

Guards fail closed (the maintainer, 12:55): a command that fails, times out or prints nothing parsable leaves its field
None (ci_workers the string 'error') and adds a line to `errors`; summarize.py counts a request with any error, or with
CI workers other than 0, as invalid.

usage: covariates.py OUT.jsonl LABEL      (test hook: STATE_PROBE_PGREP replaces /usr/bin/pgrep)
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PGREP = os.environ.get('STATE_PROBE_PGREP', '/usr/bin/pgrep')


def main():
    out, label = sys.argv[1], sys.argv[2]
    errors = []

    def sh(*c, ok=(0,), timeout=15):
        try:
            r = subprocess.run(c, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            errors.append(f'{c[0]}: {type(e).__name__}')
            return None, ''
        if r.returncode not in ok:
            errors.append(f'{" ".join(c[:3])}: exit {r.returncode} {r.stderr.strip()[:80]}')
            return r.returncode, ''
        return r.returncode, r.stdout

    t0 = time.time()
    s = dict(label=label, epoch_ms=round(t0 * 1000), local=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0)))
    ts = sh(str(HERE / 'thermalstate'))[1].split()
    s['thermal_state'] = int(ts[0]) if len(ts) == 2 and ts[0].isdigit() else None
    s['low_power_mode'] = int(ts[1]) if len(ts) == 2 and ts[1].isdigit() else None
    if s['thermal_state'] is None:
        errors.append('thermalstate: unparsed')
    therm = sh('pmset', '-g', 'therm')[1]
    if not therm.strip():
        errors.append('pmset -g therm: empty')
    s['therm'] = '; '.join(l.strip() for l in therm.splitlines() if l.strip())
    s['therm_limits'] = {k: int(v) for k, v in re.findall(r'(CPU_Speed_Limit|Scheduler_Limit|CPU_Available_CPUs)\s*=\s*(\d+)', therm)}
    s['thermal_warning'] = bool(therm.strip()) and 'No thermal warning level has been recorded' not in therm
    s['performance_warning'] = bool(therm.strip()) and 'No performance warning level has been recorded' not in therm
    m = re.search(r'^\s*(?:powermode|lowpowermode)\s+(\d+)', sh('pmset', '-g')[1], re.M)
    s['powermode'] = int(m.group(1)) if m else None
    if m is None:
        errors.append('pmset -g: no power mode')
    batt = sh('pmset', '-g', 'batt')[1]
    s['ac'] = ('AC Power' in batt) if batt.strip() else None
    if s['ac'] is None:
        errors.append('pmset -g batt: empty')
    load = sh('sysctl', '-n', 'vm.loadavg')[1].strip(' {}\n')
    s['load'] = load if re.match(r'^[\d.]+ [\d.]+ [\d.]+$', load) else None
    if s['load'] is None:
        errors.append(f'vm.loadavg unparsed: {load[:40]!r}')
    for key in ('kern.memorystatus_level', 'kern.memorystatus_vm_pressure_level'):
        v = sh('sysctl', '-n', key)[1].strip()
        s[key.split('.')[-1]] = int(v) if v.isdigit() else None
    m = re.search(r'used = ([\d.]+)M', sh('sysctl', '-n', 'vm.swapusage')[1])
    s['swap_used_mb'] = float(m.group(1)) if m else None
    # pgrep: 0 = workers found, 1 = none; anything else is an error, never 0 workers
    rc, pids = sh(PGREP, '-f', 'bin/Runner[.]Worker', ok=(0, 1))
    s['ci_workers'] = len(pids.split()) if rc in (0, 1) else 'error'
    _, top = sh('top', '-l', '2', '-s', '1', '-n', '8', '-o', 'cpu', '-stats', 'pid,cpu,rsize,command')
    rows = top.strip().split('\n')
    heads = [i for i, l in enumerate(rows) if l.lstrip().startswith('PID')]
    if len(heads) < 2:
        errors.append('top: second sample missing')
    s['top'] = [' '.join(l.split()) for l in rows[heads[-1] + 1:heads[-1] + 9]] if len(heads) >= 2 else []
    s['errors'] = errors
    s['seconds'] = round(time.time() - t0, 2)
    with open(out, 'a') as f:
        f.write(json.dumps(s) + '\n')


if __name__ == '__main__':
    main()
