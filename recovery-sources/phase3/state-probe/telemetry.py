"""Phase 3 slow-state probe telemetry (the maintainer, 2026-12-14 10:00 and 10:30).

  macmon       /opt/homebrew/bin/macmon pipe -i 100 (no sudo; Apple's IOReport counters). One JSON line per sample, cut to
               the fields the summary uses (GPU active frequency, active ratio, GPU/RAM/DCS/CPU/system power,
               temperatures, P/E-cluster frequency, memory pressure), plus macmon's own UTC timestamp and recv_ms: the
               wall time (epoch ms) we received the sample, for alignment with the probe's epoch-ms marks. StateProbe
               starts and stops it per cell (cells marked .t); campaign.py runs it per process for llama.cpp and MLX.
  powermetrics The validation of macmon's GPU frequency, once per window, only in the exact form the maintainer's sudoers
               entry allows: `sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 -n 600 > FILE` (60 s; stdout
               redirected; no -o, no other flags). StateProbe launches it at its .v cell. `sudo-check` asks sudo whether
               that exact command may run without a password (sudo -n -l; nothing runs), and summarize.py parses the
               text output (parse_powermetrics below).

usage: telemetry.py macmon OUT.jsonl [INTERVAL_MS]     (until SIGTERM/SIGINT; flushes every line)
       telemetry.py sudo-check                        (exit 0 when the exact powermetrics command is allowed)
"""
import json
import re
import signal
import subprocess
import sys
import time
from datetime import datetime

MACMON = '/opt/homebrew/bin/macmon'
POWERMETRICS = ['/usr/bin/powermetrics', '--samplers', 'gpu_power', '-i', '100', '-n', '600']
KEEP = ('timestamp', 'gpu_freq_mhz', 'gpu_active_ratio', 'gpu_power', 'gpu_ram_power', 'dcs_power', 'ram_power', 'cpu_power',
        'ane_power', 'all_power', 'sys_power', 'pcpu_freq_mhz', 'ecpu_freq_mhz', 'pcpu_active_ratio', 'ecpu_active_ratio')


def macmon(out, interval):
    proc = subprocess.Popen([MACMON, 'pipe', '-i', interval], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def stop(*_):
        proc.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with open(out, 'a') as f:
        f.write(json.dumps(dict(kind='start', recv_ms=round(time.time() * 1000, 1))) + '\n')
        f.flush()
        for line in proc.stdout:
            recv = round(time.time() * 1000, 1)
            try:
                d = json.loads(line)
            except ValueError:
                continue
            r = {k: d.get(k) for k in KEEP}
            r['recv_ms'] = recv
            t = d.get('temp') or {}
            r['gpu_temp'] = t.get('gpu_temp_avg')
            r['cpu_temp'] = t.get('cpu_temp_avg')
            r['mem_pressure'] = (d.get('memory') or {}).get('pressure_level')
            f.write(json.dumps(r) + '\n')
            f.flush()
        f.write(json.dumps(dict(kind='end', recv_ms=round(time.time() * 1000, 1), exit=proc.wait())) + '\n')


PM = {'gpu_freq_mhz': re.compile(r'GPU HW active frequency:\s*([\d.]+)\s*MHz'),
      'gpu_active_pct': re.compile(r'GPU HW active residency:\s*([\d.]+)%'),
      'gpu_idle_pct': re.compile(r'GPU idle residency:\s*([\d.]+)%'),
      'gpu_power_mw': re.compile(r'GPU Power:\s*([\d.]+)\s*mW')}
HEADER = re.compile(r'\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\) \*\*\*')


def parse_powermetrics(text, launch_ms):
    """Samples of powermetrics' text output, each with its estimated end time (epoch ms).

    The file has no sub-second stamps: each header carries a wall time to the second and the sample's elapsed ms. Sample
    i ends at T0 + cum_i (cumulative elapsed); every header bounds T0 to [H_i - cum_i, H_i + 1 s - cum_i) if the header
    time is the sample's end (truncated to the second). The intersection over 600 samples pins T0 to well under 100 ms;
    if it is empty (the header is the start, or the clock stepped), T0 falls back to the launch time.
    """
    samples, cum = [], 0.0
    for block in text.split('*** Sampled system activity')[1:]:
        block = '*** Sampled system activity' + block
        m = HEADER.search(block)
        if not m:
            continue
        cum += float(m.group(2))
        s = dict(elapsed_ms=float(m.group(2)), cum_ms=cum)
        try:
            s['header_ms'] = datetime.strptime(m.group(1), '%a %b %d %H:%M:%S %Y %z').timestamp() * 1000
        except ValueError:
            s['header_ms'] = None
        for k, rx in PM.items():
            mm = rx.search(block)
            if mm:
                s[k] = float(mm.group(1))
        samples.append(s)
    lo, hi = -float('inf'), float('inf')
    for s in samples:
        if s['header_ms'] is not None:
            lo = max(lo, s['header_ms'] - s['cum_ms'])
            hi = min(hi, s['header_ms'] + 1000 - s['cum_ms'])
    if lo <= hi and lo > -float('inf'):
        t0, how = (lo + hi) / 2, f'headers (+/- {(hi - lo) / 2:.0f} ms)'
    else:
        t0, how = launch_ms, 'launch time (headers inconsistent)'
    for s in samples:
        s['end_ms'] = t0 + s['cum_ms']
    return samples, how


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    what = sys.argv[1]
    if what == 'sudo-check':
        r = subprocess.run(['sudo', '-n', '-l', *POWERMETRICS], capture_output=True, text=True, timeout=30)
        ok = r.returncode == 0
        print('sudo powermetrics: ' + ('allowed: ' + r.stdout.strip() if ok else f'not allowed ({r.stderr.strip()[:120]})'))
        sys.exit(0 if ok else 1)
    if what == 'macmon' and len(sys.argv) >= 3:
        macmon(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '100')
        return
    sys.exit(__doc__)


if __name__ == '__main__':
    main()
