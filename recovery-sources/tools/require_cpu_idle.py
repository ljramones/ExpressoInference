"""Pre-process CPU-idle check, measurement protocol v2 (the maintainer, 2026-12-15 19:10; see MEASUREMENT-PROTOCOL.md).

Runs right before each timed process (after the cool-down and the display-off). It takes one short `top` sample (--samples
one-second intervals; top's first sample has no CPU delta and is dropped), averages each process's CPU over it, then reads
the 1-minute load average. It FAILS (exit 1) if
  - any process outside the allowlist averages above the registered per-process limit, or
  - the 1-minute load average is above the registered load limit.
The failure line names the process(es) and the figures. Fixed limits. Bounded re-sampling (the maintainer, 2026-12-15
21:5x, after the calibration showed daemon bursts in about 1 of 4 five-second windows at clean idle): the check passes at
the first sample under both limits; if a sample is over, it re-samples every resample_interval_s, and after max_wait_s it
fails closed, naming the process(es) of the last sample.

The limits and the allowlist come from the thresholds file (default tools/cpu-idle-thresholds.json), set from a clean idle
state (Finder relaunched, the Docker VM stopped, display off, inside a declared window; tools/cpu_idle_calibrate.py). The
allowlist may name only processes that the calibration measured as idle. The harness's own processes are not in the
allowlist; they are excluded by identity: this check, its parent chain (the driver), the `top` it runs, and caffeinate
(the window's wake assertion).

Fails closed: a missing or unparsed thresholds file ("thresholds not registered"), `top` or `sysctl` failing, timing out or
giving output it cannot parse, or an unwritable --out file. Last line "CPU IDLE: ..." (exit 0) or "CPU IDLE FAIL: ..." (exit 1).
Test hooks (fail-closed suites only): CPU_IDLE_TOP replaces the top command; CPU_IDLE_SYSCTL replaces sysctl."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

TOP = os.environ.get('CPU_IDLE_TOP', '/usr/bin/top')
SYSCTL = os.environ.get('CPU_IDLE_SYSCTL', '/usr/sbin/sysctl')
HARNESS = {'top', 'caffeinate'}
DEFAULT_THRESHOLDS = Path(__file__).resolve().parent / 'cpu-idle-thresholds.json'


def ancestors():
    pids, pid = {os.getpid()}, os.getpid()
    for _ in range(20):
        r = subprocess.run(['/bin/ps', '-o', 'ppid=', '-p', str(pid)], capture_output=True, text=True, timeout=10)
        if r.returncode != 0 or not r.stdout.strip().isdigit():
            break
        pid = int(r.stdout.strip())
        if pid <= 1:
            break
        pids.add(pid)
    return pids


def thresholds(path):
    try:
        t = json.loads(Path(path).read_text())
        lim, load, allow = float(t['per_process_limit_pct']), float(t['load1_limit']), list(t['allowlist'])
        every, wait = float(t['resample_interval_s']), float(t['max_wait_s'])
        if lim <= 0 or load <= 0 or every <= 0 or wait < 0 or not all(isinstance(x, str) and x for x in allow):
            raise ValueError('a limit is not positive or an allowlist entry is not a name')
        return lim, load, set(allow), every, wait, t
    except Exception as e:  # noqa: BLE001 - fail closed
        raise RuntimeError(f'thresholds not registered ({path}: {type(e).__name__})') from None


def sample(n, skip):
    r = subprocess.run([TOP, '-l', str(n + 1), '-s', '1', '-n', '60', '-o', 'cpu', '-stats', 'pid,cpu,command'],
                       capture_output=True, text=True, timeout=60 + 2 * n)
    if r.returncode != 0:
        raise RuntimeError(f'top exit {r.returncode}')
    blocks = re.split(r'^\s*PID\s+%CPU\s+COMMAND\s*$', r.stdout, flags=re.M)[1:]
    if len(blocks) != n + 1:
        raise RuntimeError(f'top gave {len(blocks)} samples, expected {n + 1}')
    total, names = {}, {}
    for block in blocks[1:]:          # the first sample has no CPU delta
        for line in block.splitlines():
            if not line.strip():
                continue
            if re.match(r'^\S.*:', line):  # the next sample's header lines
                break
            m = re.match(r'^\s*(\d+)\s+([\d.]+)\s+(.+?)\s*$', line)
            if not m:
                raise RuntimeError(f'unparsed top line: {line.strip()[:60]!r}')
            pid, cmd = int(m.group(1)), m.group(3)
            if pid in skip or cmd in HARNESS:
                continue
            total[pid] = total.get(pid, 0.0) + float(m.group(2))
            names[pid] = cmd
    if not names:
        raise RuntimeError('no process rows in the top samples')
    avg = sorted(({'pid': p, 'command': names[p], 'avg_cpu': round(total[p] / n, 1)} for p in total), key=lambda x: -x['avg_cpu'])
    s = subprocess.run([SYSCTL, '-n', 'vm.loadavg'], capture_output=True, text=True, timeout=10)
    lm = re.match(r'^\{\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\}$', s.stdout.strip())
    if s.returncode != 0 or not lm:
        raise RuntimeError('vm.loadavg unreadable')
    return avg, [float(lm.group(i)) for i in (1, 2, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thresholds', default=str(DEFAULT_THRESHOLDS))
    ap.add_argument('--samples', type=int, default=5, help='one-second intervals averaged (after top\'s first sample)')
    ap.add_argument('--out')
    a = ap.parse_args()
    rec, code = {'protocol': 'v2', 'thresholds_file': a.thresholds, 'samples': a.samples, 'pass': False, 'tries': []}, 1
    try:
        lim, load_lim, allow, every, wait, t = thresholds(a.thresholds)
        rec['thresholds'] = {'per_process_limit_pct': lim, 'load1_limit': load_lim, 'allowlist': sorted(allow),
                             'resample_interval_s': every, 'max_wait_s': wait, 'registered': t.get('registered')}
        skip, t0 = ancestors(), time.time()
        while True:
            avg, load = sample(a.samples, skip)
            over = [p for p in avg if p['command'] not in allow and p['avg_cpu'] > lim]
            busiest = next((p for p in avg if p['command'] not in allow), avg[0])
            rec['tries'].append({'t_s': round(time.time() - t0, 1), 'top': avg[:5], 'load': load,
                                 'over': [p['command'] for p in over]})
            if not over and load[0] <= load_lim:
                line, code = (f'CPU IDLE: busiest {busiest["command"]} {busiest["avg_cpu"]:.1f}% over {a.samples} s '
                              f'(limit {lim:g}%), load {load[0]:.2f} (limit {load_lim:g}), after {time.time() - t0:.0f} s '
                              f'({len(rec["tries"])} sample(s))'), 0
                rec['pass'] = True
                break
            if time.time() - t0 + every > wait:
                counts = {}
                for tr in rec['tries']:
                    for c in tr['over']:
                        counts[c] = counts.get(c, 0) + 1
                worst = sorted(counts.items(), key=lambda kv: -kv[1])
                after = (f' after {time.time() - t0:.0f} s ({len(rec["tries"])} sample(s))'
                         + (('; over the limit in the most samples: ' + ', '.join(f'{c} {k} of {len(rec["tries"])}' for c, k in worst[:3]))
                            if worst else ''))
                if over:
                    line = ('CPU IDLE FAIL: ' + ', '.join(f'{p["command"]} (pid {p["pid"]}) averaged {p["avg_cpu"]:.1f}%' for p in over[:3])
                            + f' over {a.samples} s (limit {lim:g}%)' + (f'; load {load[0]:.2f}' if load[0] > load_lim else '') + after)
                else:
                    line = (f'CPU IDLE FAIL: 1-minute load average {load[0]:.2f} (limit {load_lim:g}); busiest {busiest["command"]} '
                            f'(pid {busiest["pid"]}) {busiest["avg_cpu"]:.1f}%' + after)
                break
            time.sleep(every)
    except Exception as e:  # noqa: BLE001 - any error is a failure (fail closed)
        line, code = f'CPU IDLE FAIL: {str(e)[:160] or type(e).__name__}', 1
    rec['verdict'] = line
    if a.out:
        try:
            Path(a.out).write_text(json.dumps(rec, indent=1))
        except OSError as e:
            line, code = f'CPU IDLE FAIL: cannot write {a.out}: {e.strerror}', 1
    print(line)
    sys.exit(code)


if __name__ == '__main__':
    main()
