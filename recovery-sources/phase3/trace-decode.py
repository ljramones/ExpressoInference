"""Metal System Trace of decode at 4K (the maintainer, 2026-12-13 19:50, item 2): in-situ kernel start/end, overlaps and idle
gaps per layer, for the base arm and the best arm. One xctrace recording per arm, each a short BenchRun on the frozen arm
build (4K prefill, then DECODE steps of decode() and of generate()), under the GPU lock and a wake assertion, display off.
Diagnostic only: the trace's own overhead is not a timing result.

usage: trace-decode.py OUT NAME ARM [JVM flags...]     e.g. trace-decode.py OUT base p3-ladder-b
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ladder', HERE / 'ladder-campaign.py')
ladder = importlib.util.module_from_spec(spec); spec.loader.exec_module(ladder)
w73 = ladder.w73

out, name, arm, flags = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
DECODE = 20
DEPTH = os.environ.get('TRACE_DEPTH', '4096')   # 32768 for the 32K traces (2026-12-13 22:25)
cp, info, lock = ladder.arm_classpath(arm)
JAVA = shutil.which('java')   # the same java the ladder runs (PATH)
tokens = w73.ARMS_DIR / arm / 'src/bench/fixtures/tokens-32k.csv'
for f in (Path(w73.GGUF), tokens):
    if not f.is_file():
        sys.exit(f'MISSING INPUT: {f}')
trace = out / f'{name}.trace'
run = out / f'{name}-run'
run.mkdir(exist_ok=True)
if not w73.power():
    sys.exit('not on AC in High Power mode')
w73.wait_for_ci()
time.sleep(30)
subprocess.run(['pmset', 'displaysleepnow'])
TEMPLATE = os.environ.get('TRACE_TEMPLATE', 'Metal System Trace')   # a path: e.g. a copy with the shader timeline on
cmd = ['python3', lock, '--', 'xcrun', 'xctrace', 'record', '--template', TEMPLATE, '--output', str(trace),
       '--time-limit', os.environ.get('TRACE_LIMIT', '120s'), '--no-prompt', '--launch', '--',
       JAVA, '--enable-native-access=ALL-UNNAMED', '-Xmx10g', *flags,
       '-cp', cp, 'BenchRun', w73.GGUF, str(tokens), DEPTH, str(DECODE), '1', '1', w73.PRECISION, str(run)]
t0 = time.time()
r = subprocess.run(cmd, capture_output=True, text=True, cwd=w73.ARMS_DIR / arm / 'src')
(out / f'{name}.log').write_text(' '.join(cmd) + '\n\n' + r.stdout + r.stderr)
print(f'{time.strftime("%H:%M:%S")} trace {name}: exit {r.returncode}, {time.time() - t0:.0f} s, {trace}')
