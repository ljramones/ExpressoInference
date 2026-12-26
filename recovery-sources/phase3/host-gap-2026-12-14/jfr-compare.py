"""Host-gap investigation: compare JFR execution samples of the integrated default and the SKINNY arm (Larry 23:35).

For each OUT_DIR/<arm>-<depth>.jfr (with its <arm>-<depth>.log holding HostLoop's "host loop: ... N steps" line):
`jfr print --json --events jdk.ExecutionSample,jdk.NativeMethodSample --stack-depth 64`, then per thread and per method
(Class.method) the inclusive sample count (a method counted once per sample) and the self count (top frame), per 1000
decode steps. Reported: samples per thread; the two suspect groups (the sampler's retirement probe; the fast routes'
precondition checks); and the methods whose inclusive samples per 1000 steps rose most from the SKINNY arm to the
integrated arm, per depth. A sample is ~1 ms of one thread's time (1 ms period). Fails closed: a missing or unparsed file
or step count stops with "JFR COMPARE FAIL".
Usage: jfr-compare.py OUT_DIR > report.md
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1])
ARMS = ('p3-integ', 'p3-s1')
SUSPECTS = {
    'sampler retirement probe': re.compile(r'(Sampler\.(acquire|released|probe|free)|GpuBuffer\.map|\.map$|ComputeException\.<init>|'
                                           r'Throwable\.(fillInStackTrace|<init>)|StackTrace)', re.I),
    'fast-route preconditions': re.compile(r'(Fits$|Compiles$|fastShape|upgateVariantFor|PrimitiveRoute|DeviceProfiles|forDevice|'
                                           r'capabilities$|localSize|groupSharedBytes|fusedGroups|pairedFits|\.path$)'),
}


def fail(msg):
    print('JFR COMPARE FAIL: ' + msg)
    sys.exit(1)


def frames_of(ev):
    st = (ev.get('values') or {}).get('stackTrace') or {}
    out = []
    for f in st.get('frames') or []:
        m = f.get('method') or {}
        cls = ((m.get('type') or {}).get('name') or '?').split('.')[-1]
        out.append(f'{cls}.{m.get("name", "?")}')
    return out


def load(arm, depth):
    jfr, log = D / f'{arm}-{depth}.jfr', D / f'{arm}-{depth}.log'
    if not jfr.is_file() or not log.is_file():
        fail(f'missing {jfr.name} or {log.name}')
    m = re.search(r'host loop: depth (\d+), (\d+) cycles, (\d+) steps, ([\d.]+) s, ([\d.]+) ms wall per step; mean \(inter-token wall - GPU\) ([-\d.]+) ms',
                  log.read_text())
    if not m:
        fail(f'{log.name}: no "host loop:" line')
    steps = int(m.group(3))
    p = subprocess.run(['jfr', 'print', '--json', '--events', 'jdk.ExecutionSample,jdk.NativeMethodSample', '--stack-depth', '64', str(jfr)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        fail(f'jfr print {jfr.name}: exit {p.returncode}: {p.stderr[:200]}')
    try:
        events = json.loads(p.stdout)['recording']['events']
    except Exception as e:  # noqa: BLE001
        fail(f'{jfr.name}: unparsed JSON ({type(e).__name__})')
    threads, incl, self_ = Counter(), Counter(), Counter()
    for ev in events:
        v = ev.get('values') or {}
        th = ((v.get('sampledThread') or {}).get('javaName')) or ((v.get('sampledThread') or {}).get('osName')) or '?'
        fr = frames_of(ev)
        threads[th] += 1
        if not fr:
            continue
        self_[(th, fr[0])] += 1
        for name in set(fr):
            incl[(th, name)] += 1
    return dict(steps=steps, wall_ms=float(m.group(5)), gap_ms=float(m.group(6)), threads=threads, incl=incl, self=self_, n=len(events))


def per_k(c, steps):
    return c * 1000.0 / steps


for depth in (4096, 32768):
    data = {arm: load(arm, depth) for arm in ARMS}
    print(f'## {depth} keys\n')
    for arm, d in data.items():
        print(f'- {arm}: {d["steps"]} steps, {d["wall_ms"]:.3f} ms wall per step (JFR on), mean gap {d["gap_ms"]:.3f} ms, {d["n"]} samples')
    print('\nSamples per 1000 steps by thread:\n\n| thread | p3-s1 | p3-integ | change |\n|---|---:|---:|---:|')
    ths = sorted(set(data['p3-s1']['threads']) | set(data['p3-integ']['threads']),
                 key=lambda t: -(data['p3-integ']['threads'][t] + data['p3-s1']['threads'][t]))
    for t in ths[:8]:
        a, b = per_k(data['p3-s1']['threads'][t], data['p3-s1']['steps']), per_k(data['p3-integ']['threads'][t], data['p3-integ']['steps'])
        print(f'| {t} | {a:.1f} | {b:.1f} | {b - a:+.1f} |')
    print('\nSuspect groups (inclusive samples per 1000 steps, all threads; a sample is ~1 ms of one thread):\n')
    print('| group | p3-s1 | p3-integ | change | methods seen (integrated) |\n|---|---:|---:|---:|---|')
    for g, rx in SUSPECTS.items():
        vals = {}
        for arm, d in data.items():
            # count samples (not methods) that hold any matching frame: re-derive from inclusive counts per method is
            # an over-count, so report the largest single matching method's inclusive count as a lower bound too
            ms = {k: c for k, c in d['incl'].items() if rx.search(k[1])}
            vals[arm] = (sum(ms.values()), max(ms.values()) if ms else 0, sorted({k[1] for k in ms})[:6])
        a, b = vals['p3-s1'], vals['p3-integ']
        print(f'| {g} | {per_k(a[1], data["p3-s1"]["steps"]):.1f} (sum {per_k(a[0], data["p3-s1"]["steps"]):.1f}) | '
              f'{per_k(b[1], data["p3-integ"]["steps"]):.1f} (sum {per_k(b[0], data["p3-integ"]["steps"]):.1f}) | '
              f'{per_k(b[1], data["p3-integ"]["steps"]) - per_k(a[1], data["p3-s1"]["steps"]):+.1f} | {", ".join(b[2]) or "-"} |')
    print('\nLargest rises in inclusive samples per 1000 steps (thread, method), integrated against SKINNY:\n')
    print('| thread | method | p3-s1 | p3-integ | change |\n|---|---|---:|---:|---:|')
    keys = set(data['p3-s1']['incl']) | set(data['p3-integ']['incl'])
    rise = sorted(keys, key=lambda k: -(per_k(data['p3-integ']['incl'][k], data['p3-integ']['steps'])
                                        - per_k(data['p3-s1']['incl'][k], data['p3-s1']['steps'])))
    for k in rise[:25]:
        a, b = per_k(data['p3-s1']['incl'][k], data['p3-s1']['steps']), per_k(data['p3-integ']['incl'][k], data['p3-integ']['steps'])
        print(f'| {k[0]} | {k[1]} | {a:.1f} | {b:.1f} | {b - a:+.1f} |')
    print('\nTop self (top-frame) methods, integrated:\n\n| thread | method | per 1000 steps |\n|---|---|---:|')
    for k, c in data['p3-integ']['self'].most_common(15):
        print(f'| {k[0]} | {k[1]} | {per_k(c, data["p3-integ"]["steps"]):.1f} |')
    print()
print('JFR COMPARE DONE')
