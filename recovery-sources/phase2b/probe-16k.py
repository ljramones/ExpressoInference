"""Phase 2b 16K probe (Larry, 2026-12-13 10:05, option a): do the overnight sweep's slow-step bursts at 16K start at the same
key count in every run (our code, e.g. a C2.4 plan boundary: fix before closing 2b), or at random positions with the
canary slow during them (a clock state: close the row with the exception, track in Phase 3)?

Runs probe-16k/BurstProbe.java on the frozen p3-2b arm (provenance rechecked as in overnight.py) at 16K x3, 12K x2 and
20K x2, interleaved: 16K, 12K, 20K, 16K, 12K, 20K, 16K. Per run: 4 plain decode cycles (BenchRun's), 6 mixed cycles
(every odd step profiled: canary and kernels during bursts), 4 generate() cycles (each token's gap and key count).
w7-3-step.py's conditions: 90 s cool-down, GPU lock per run, waits for CI; display off (pmset displaysleepnow) before
every run; machine samples every 20 s (overnight.py's). Larry paused software updates and screen savers for the probe.

usage: probe-16k.py OUT   (under caffeinate -i -s via probe-16k.sh; never under the GPU lock)
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('overnight', HERE / 'overnight.py')
ov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ov)
w73 = ov.w73

ARM = 'p3-2b'
ORDER = (16384, 12288, 20480, 16384, 12288, 20480, 16384)
PLAIN, MIXED, GEN = 4, 6, 4


def main():
    out = Path(sys.argv[1])
    if (out / 'runs.jsonl').exists():
        sys.exit(f'{out}/runs.jsonl exists: move the earlier run aside')
    out.mkdir(parents=True, exist_ok=True)
    base = w73.ARMS_DIR / ARM
    arm_json = base / 'arm.json'
    if not arm_json.is_file():
        sys.exit(f'MISSING INPUT: {arm_json}')
    info = json.loads(arm_json.read_text())
    if w73.sha256(info['engine_jar']) != info['engine_jar_sha256']:
        sys.exit('p3-2b: engine jar changed since setup')
    runtime = (base / 'src/target/runtime-cp.txt').read_text().strip().split(':')
    for p in runtime:
        if w73.sha256(p) != info['runtime'][Path(p).name]:
            sys.exit(f'p3-2b: runtime jar {p} changed since setup')
    tokens = base / 'src/bench/fixtures/tokens-32k.csv'
    if w73.sha256(tokens) != w73.TOKENS_SHA:
        sys.exit('tokens-32k.csv is not PR #5\'s input')
    if w73.sha256(w73.GGUF) != w73.GGUF_SHA:
        sys.exit('model is not PR #5\'s')
    src = HERE / 'probe-16k/BurstProbe.java'
    if not src.is_file():
        sys.exit(f'MISSING INPUT: {src}')
    classes = out / 'classes'
    cp = ':'.join([info['engine_jar'], *runtime])
    r = subprocess.run(['javac', '--release', '25', '-cp', cp, '-d', str(classes), str(src)], capture_output=True, text=True)
    rc = r.returncode
    (out / 'javac.log').write_text(r.stdout + r.stderr)
    if rc != 0:
        sys.exit(f'javac exit {rc}: see {out}/javac.log')
    lock = str(base / 'src/scripts/with-benchmark-lock.py')
    (out / 'environment.json').write_text(json.dumps(dict(
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), arm=info, order=ORDER, plain=PLAIN, mixed=MIXED, gen=GEN,
        cooldown_s=w73.COOLDOWN, probe_sha256=w73.sha256(src), notes='Larry paused software updates and screen savers',
        sw_vers=ov.sh('sw_vers'), pmset=ov.sh('pmset', '-g'), power_ok=w73.power()), indent=1))
    log = open(out / 'runs.jsonl', 'a')
    for n, depth in enumerate(ORDER):
        d = out / f'run-{n}-{depth}'
        rec = dict(n=n, depth=depth, dir=d.name)
        try:
            if not w73.power():
                raise SystemExit('not on AC in High Power mode')
            rec['ci_wait_s'] = w73.wait_for_ci()
            time.sleep(w73.COOLDOWN)
            subprocess.run(['pmset', 'displaysleepnow'])
            t0 = time.time()
            cmd = ['python3', lock, '--', 'java', '--enable-native-access=ALL-UNNAMED', '-Xmx10g', '-cp', f'{classes}:{cp}',
                   'BurstProbe', w73.GGUF, str(tokens), str(depth), str(d), str(PLAIN), str(MIXED), str(GEN)]
            res, samples = ov.with_samples(lambda: subprocess.run(cmd, capture_output=True, text=True))
            rc = res.returncode
            (out / f'{d.name}.log').write_text(res.stdout + res.stderr)
            rec.update(exit=rc, complete='PROBE_COMPLETE' in res.stdout, started=time.strftime('%H:%M:%S', time.localtime(t0)),
                       seconds=round(time.time() - t0), power_ok=w73.power(), ci_during_run=w73.ci_running(),
                       sleep_events=w73.sleep_events_since(t0), samples=samples)
        except (Exception, SystemExit) as failure:
            rec.update(exit=-1, failed=f'{type(failure).__name__}: {failure}')
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(json.dumps({k: rec.get(k) for k in ('n', 'depth', 'started', 'exit', 'complete', 'seconds', 'failed')}), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
