#!/usr/bin/env python3
"""Regenerate the public benchmark tables from SHA-256-pinned inputs (Phase 1 harness).

    python3 bench/run.py OUTPUT [--sections LIST] [--model GGUF] [--fixtures DIR]

It re-executes itself under caffeinate and the shared GPU lock, then:
  1. verifies every pinned input (bench/inputs.json, oracle/llama-cpp.json) and builds the engine and the oracle;
  2. records the machine, power mode, OS, toolchain and every input hash (environment.json);
  3. runs the sections in order, each run in a fresh process, with a 90 s idle before every cooled run;
  4. writes report.md and results.json (bench/report.py).
Sections: gates, bandwidth, sweep, repeats, profile, llama.cpp, mlx, sustained (default: all).
Runs are refused unless the Mac is on AC power in High Power mode. A run is marked invalid if the Mac slept or a
GitHub Actions job on this Mac overlapped it or its idle (runner logs under EXPRESSO_RUNNER_DIAG, default
~/actions-runner/*/_diag). Every timed engine run ends with one profiled decode cycle: the report's canary marks a run
invalid when a canary kernel's GPU time per step deviates from the median of its depth and tier by more than the
suite's canary_tolerance (inputs.json).
Environment: EXPRESSO_GGUF (checkpoint path), EXPRESSO_FIXTURES (reference fixtures; default
~/actions-runner/fixtures/expresso), EXPRESSO_BENCH_HOME (caches; default ~/.cache/expresso-bench),
EXPRESSO_BENCH_SUITE (JSON overriding bench/inputs.json "suite" keys, for trial runs; recorded in environment.json).
"""
import argparse
import calendar
import glob
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INPUTS = json.loads((HERE / 'inputs.json').read_text())
SUITE = dict(INPUTS['suite'], **json.loads(os.environ.get('EXPRESSO_BENCH_SUITE', '{}')))  # override keys for trial runs
SECTIONS = ['gates', 'bandwidth', 'sweep', 'repeats', 'profile', 'llama.cpp', 'mlx', 'sustained']
BENCH_HOME = Path(os.environ.get('EXPRESSO_BENCH_HOME') or Path.home() / '.cache/expresso-bench')
FIXTURES = Path(os.environ.get('EXPRESSO_FIXTURES') or Path.home() / 'actions-runner/fixtures/expresso')
RUNNER_DIAG = os.environ.get('EXPRESSO_RUNNER_DIAG') or str(Path.home() / 'actions-runner/*/_diag')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cmd(*c, **kw):
    return subprocess.run(c, capture_output=True, text=True, **kw).stdout.strip()


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


# ---------------------------------------------------------------- machine state

def power_state():
    batt = cmd('pmset', '-g', 'batt').splitlines()
    mode = re.search(r'^\s*powermode\s+(\d+)', cmd('pmset', '-g'), re.M)
    return dict(source=batt[0] if batt else '', on_ac="'AC Power'" in (batt[0] if batt else ''),
                powermode=int(mode.group(1)) if mode else None)


def sleep_events_since(epoch):
    """Sleep and wake entries in the power log stamped at or after epoch (the log rotates, so counting lines is unsafe)."""
    events = []
    for line in cmd('pmset', '-g', 'log').splitlines():
        if ' Sleep  ' not in line and 'Wake  ' not in line:
            continue
        try:
            stamp = time.mktime(time.strptime(line[:25], '%Y-%m-%d %H:%M:%S %z'))
        except ValueError:
            continue
        if stamp >= epoch - 1:
            events.append(line.strip()[:120])
    return events


def ci_jobs_between(start, end):
    """GitHub Actions jobs on this Mac that overlapped [start, end]: each job writes Worker_<UTC start>.log in its
    runner's _diag directory and keeps writing it until the job ends. The GPU lock keeps CI off the GPU, not the CPU."""
    jobs = []
    for log_file in glob.glob(os.path.join(RUNNER_DIAG, 'Worker_*-utc.log')):
        stamp = re.search(r'Worker_(\d{8}-\d{6})-utc\.log$', log_file)
        if not stamp:
            continue
        began = calendar.timegm(time.strptime(stamp.group(1), '%Y%m%d-%H%M%S'))
        if began <= end and os.path.getmtime(log_file) >= start:
            jobs.append(os.path.relpath(log_file, Path.home()))
    return sorted(jobs)


def machine():
    return dict(model=cmd('sysctl', '-n', 'hw.model'), chip=cmd('sysctl', '-n', 'machdep.cpu.brand_string'),
                memory_bytes=int(cmd('sysctl', '-n', 'hw.memsize') or 0), gpu_cores=gpu_cores(),
                macos=cmd('sw_vers', '-productVersion'), build=cmd('sw_vers', '-buildVersion'), arch=platform.machine(),
                java=subprocess.run(['java', '-version'], capture_output=True, text=True).stderr.strip().splitlines()[0],
                power=power_state(), thermal=cmd('pmset', '-g', 'therm'))


def gpu_cores():
    m = re.search(r'Total Number of Cores:\s*(\d+)', cmd('system_profiler', 'SPDisplaysDataType'))
    return int(m.group(1)) if m else None


def require_ready(where):
    p = power_state()
    want = INPUTS['machine']['require_power_mode']
    if not p['on_ac'] or p['powermode'] != want:
        sys.exit(f'{where}: need AC power and powermode {want} (High Power); found {p}')


# ---------------------------------------------------------------- inputs and builds

def verify_inputs(model):
    if sha(model) != INPUTS['model']['sha256']:
        sys.exit(f'{model} is not the pinned checkpoint {INPUTS["model"]["sha256"]}')
    hashes = dict(model=INPUTS['model']['sha256'])
    for name, t in INPUTS['tokens'].items():
        if sha(REPO / t['file']) != t['sha256']:
            sys.exit(f'{t["file"]} does not match its pinned SHA-256')
        hashes[f'tokens_{name}'] = t['sha256']
    sums = FIXTURES / 'SHA256SUMS'
    listed = set()
    for line in sums.read_text().splitlines():
        digest, file = line.split(maxsplit=1)
        file = file.lstrip('*').removeprefix('./')
        if sha(FIXTURES / file) != digest:
            sys.exit(f'fixture {file} does not match {sums}')
        listed.add(file.split('/')[0])
    if missing := {'4k', '4k-engine', '32k', '32k-engine'} - listed:
        sys.exit(f'{sums} lists nothing in {sorted(missing)}')
    hashes['fixtures_sha256sums'] = sha(sums)
    return hashes


# Phase 2a: while DynamisMLKernels is pinned (contract v2 in progress), the engine can't equal the 0.1.x capture byte
# for byte, so the gates check the llama.cpp references only; W7 freezes the new capture.
KERNELS_PIN = REPO / '.github/scripts/kernels-pin'


def build_engine():
    m2 = BENCH_HOME / 'm2'
    subprocess.run(['bash', REPO / '.github/scripts/install-bundles.sh'], env=dict(os.environ, MAVEN_REPOSITORY=str(m2)),
                   check=True, stdout=subprocess.DEVNULL)
    if KERNELS_PIN.is_file():   # Phase 2a: DynamisMLKernels built from its pinned commit until W6
        subprocess.run(['bash', REPO / '.github/scripts/install-pinned-kernels.sh'], env=dict(os.environ, MAVEN_REPOSITORY=str(m2)),
                       check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['mvn', '-B', '-q', '-ntp', f'-Dmaven.repo.local={m2}', '-DskipTests', 'clean', 'package',
                    'org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath', '-DincludeScope=runtime',
                    '-Dmdep.outputFile=target/runtime-cp.txt'], cwd=REPO, check=True)
    jars = [j for j in (REPO / 'target').glob('expresso-inference-*.jar') if not j.name.endswith('-sources.jar')]
    if len(jars) != 1:
        sys.exit('expected one engine JAR')
    cp = os.pathsep.join([str(jars[0]), (REPO / 'target/runtime-cp.txt').read_text().strip()])
    classes = REPO / 'target/bench-classes'
    classes.mkdir(exist_ok=True)
    subprocess.run(['javac', '--release', '25', '-cp', cp, '-d', classes, HERE / 'BenchRun.java'], check=True)
    return dict(classpath=str(classes) + os.pathsep + cp, jar_sha256=sha(jars[0]),
                kernels_pin=KERNELS_PIN.read_text().strip() if KERNELS_PIN.is_file() else None,
                runtime={Path(p).name: sha(p) for p in cp.split(os.pathsep)[1:]})


def build_oracle():
    subprocess.run([sys.executable, REPO / 'oracle/build.py'], check=True, stdout=subprocess.DEVNULL)
    root = Path(cmd(sys.executable, REPO / 'oracle/build.py', '--print-dir'))
    manifest = json.loads((root / 'build-manifest.json').read_text())
    for rel, digest in manifest['binaries'].items():
        if sha(root / rel) != digest:
            sys.exit(f'oracle binary {rel} changed since its build')
    return root, manifest


def mlx_env():
    venv = BENCH_HOME / 'mlx-venv'
    py = venv / 'bin/python'
    spec = INPUTS['mlx']
    if not py.exists():
        subprocess.run([spec['python'], '-m', 'venv', venv], check=True)
        subprocess.run([py, '-m', 'pip', 'install', '-q', *spec['requirements']], check=True)
    frozen = set(cmd(str(py), '-m', 'pip', 'freeze').lower().splitlines())
    missing = [r for r in spec['requirements'] if r.lower() not in frozen]
    if missing:
        sys.exit(f'MLX environment {venv} lacks {missing}')
    hf = BENCH_HOME / 'hf'
    fetch = [py, '-c', 'import sys; from huggingface_hub import snapshot_download; '
             'print(snapshot_download(sys.argv[1], revision=sys.argv[2]))', spec['model'], spec['revision']]
    try:  # a cached snapshot needs no network
        snapshot = subprocess.check_output(fetch, env=dict(os.environ, HF_HOME=str(hf), HF_HUB_OFFLINE='1'), text=True,
                                           stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        snapshot = subprocess.check_output(fetch, env=dict(os.environ, HF_HOME=str(hf)), text=True)
    snapshot = snapshot.strip().splitlines()[-1]
    return dict(python=str(py), model_dir=snapshot, hf_home=str(hf),
                versions=sorted(r for r in frozen if r.split('==')[0] in ('mlx', 'mlx-lm', 'mlx-metal')))


# ---------------------------------------------------------------- runs

class Runner:
    def __init__(self, out, lock_fd):
        self.out, self.lock_fd = out, lock_fd
        self.records = (out / 'runs.jsonl').open('a')
        self.count = sum(1 for _ in (out / 'runs.jsonl').open()) if (out / 'runs.jsonl').exists() else 0

    def run(self, section, name, command, cooled=True, env=None, cwd=REPO):
        self.count += 1
        run_dir = self.out / section / f'{self.count:03d}-{name}'
        run_dir.mkdir(parents=True)
        window = time.time()  # CI work during the idle heats the chip too
        if cooled:
            time.sleep(SUITE['cooldown_seconds'])
        require_ready(str(run_dir))
        start = time.time()
        command = [str(c).replace('{dir}', str(run_dir)) for c in command]
        with (run_dir / 'stdout.log').open('w') as so, (run_dir / 'stderr.log').open('w') as se:
            code = subprocess.run(['/usr/bin/time', '-l', *command], cwd=cwd, stdout=so, stderr=se,
                                  env=dict(os.environ, **(env or {})), pass_fds=(self.lock_fd,)).returncode
        footprint = re.search(r'(\d+)\s+peak memory footprint', (run_dir / 'stderr.log').read_text())
        power = power_state()
        slept = sleep_events_since(start)
        ci = ci_jobs_between(window, time.time())
        record = dict(section=section, name=name, dir=str(run_dir.relative_to(self.out)), exit=code, cooled=cooled,
                      started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(start)), sleep_events=slept, ci_jobs=ci,
                      seconds=round(time.time() - start, 1), peak_footprint_bytes=int(footprint.group(1)) if footprint else None,
                      power_after=power, thermal_after=cmd('pmset', '-g', 'therm'),
                      valid=code == 0 and not slept and not ci and power['on_ac'] and power['powermode'] == 2,
                      command=command)
        self.records.write(json.dumps(record) + '\n')
        self.records.flush()
        log(f'{section} {name}: exit {code} in {record["seconds"]} s, valid={record["valid"]}')
        return run_dir, record


def bench_run(engine, model, depth, cycles, generation, profile=False, decode=None, reproducible=False):
    tokens = REPO / INPUTS['tokens']['32k']['file']
    java = ['java', '--enable-native-access=ALL-UNNAMED', '-Xmx10g']
    if reproducible:
        java.append('-Ddynamisgpu.reproducible=true')
    return [*java, '-cp', engine['classpath'], 'BenchRun', model, tokens, depth, decode or SUITE['decode_tokens'],
            cycles, generation, SUITE['prefill_precision'], '{dir}', *(['profile'] if profile else [])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out', type=Path)
    p.add_argument('--sections', default=','.join(SECTIONS))
    p.add_argument('--model', type=Path, default=os.environ.get('EXPRESSO_GGUF'))
    a = p.parse_args()
    sections = a.sections.split(',')
    if unknown := set(sections) - set(SECTIONS):
        p.error(f'unknown sections {unknown}')
    if not a.model:
        p.error('give --model or set EXPRESSO_GGUF')
    if 'DYNAMISGPU_BENCHMARK_LOCK_FD' not in os.environ:
        os.execvp('caffeinate', ['caffeinate', '-i', '-s', sys.executable, str(REPO / 'scripts/with-benchmark-lock.py'), '--',
                                 sys.executable, *sys.argv])
    lock_fd = int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    os.fstat(lock_fd)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = a.model.resolve()
    require_ready('start')

    log('verifying inputs and building')
    hashes = verify_inputs(model)
    engine = build_engine()
    oracle_root, oracle = build_oracle()
    mlx = mlx_env() if 'mlx' in sections or 'bandwidth' in sections else None
    dirty = cmd('git', 'status', '--porcelain', '--untracked-files=no', cwd=REPO)
    environment = dict(started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), machine=machine(), sections=sections,
                       revision=cmd('git', 'rev-parse', 'HEAD', cwd=REPO), dirty=bool(dirty), inputs=hashes, fixtures=str(FIXTURES),
                       engine=dict(jar_sha256=engine['jar_sha256'], runtime=engine['runtime'], kernels_pin=engine['kernels_pin']),
                       oracle=dict(dir=str(oracle_root), **oracle), mlx=mlx, suite=SUITE)
    (out / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    runner = Runner(out, lock_fd)
    tools = oracle_root / 'tools'
    bench = oracle_root / 'src/build/bin/llama-bench'

    if 'gates' in sections:
        # Accuracy and identity at 4K and 32K: llama.cpp gates against the recorded references and the frozen engine capture.
        for depth, name in [(d, f'{d // 1024}k') for d in SUITE.get('gate_depths', [4096, 32768])]:
            runner.run('gates', f'checkpoint-{name}', [sys.executable, REPO / 'scripts/checkpoint.py', '--model', model,
                       '--tokens', FIXTURES / name / 'tokens.csv', '--depth', depth, '--precision', 'direct',
                       '--reference', FIXTURES / name,
                       *([] if KERNELS_PIN.is_file() else ['--runner-reference', FIXTURES / f'{name}-engine']), '--out', '{dir}/run',
                       '--cycles', '1', '--generation-cycles', '1'])
            # References regenerated by the pinned source-built llama.cpp at the same positions.
            positions = sorted(int(f.stem.split('-')[1]) for f in (FIXTURES / name).glob('logits-*.f32'))
            runner.run('gates', f'oracle-reference-{name}', [tools / 'reference', model, FIXTURES / name / 'tokens.csv', depth,
                       ','.join(map(str, positions)), '{dir}/logits'])
        runner.run('gates', 'tokenizer-parity', [sys.executable, REPO / 'src/test/tokenizer/verify.py', model,
                   f'{REPO}/target/classes:{REPO}/target/test-classes:{engine["classpath"]}', '--receipt', '{dir}/receipt.json',
                   '--oracle', oracle_root], cooled=False)

    if 'bandwidth' in sections:
        runner.run('bandwidth', 'stream', [mlx['python'], HERE / 'bandwidth.py'])

    if 'sweep' in sections:
        # Alternate ascending and descending passes so slow drift (thermal, background load) does not tilt the curve.
        for p in range(SUITE.get('sweep_passes', 1)):
            for depth in (SUITE['sweep_depths'] if p % 2 == 0 else SUITE['sweep_depths'][::-1]):
                runner.run('sweep', f'expresso-{depth}', bench_run(engine, model, depth, SUITE['decode_cycles'], SUITE['generation_cycles'], profile=True))

    if 'repeats' in sections:
        for _ in range(SUITE['repeats'] - 1):
            for depth in SUITE['repeat_depths']:
                runner.run('repeats', f'expresso-{depth}', bench_run(engine, model, depth, SUITE['decode_cycles'], SUITE['generation_cycles'], profile=True))

    if 'profile' in sections:
        for depth in SUITE['profile_depths']:
            runner.run('profile', f'default-{depth}', bench_run(engine, model, depth, 1, 0, profile=True))
            runner.run('profile', f'reproducible-{depth}', bench_run(engine, model, depth, 1, 0, profile=True, decode=32, reproducible=True))

    depths = ','.join(map(str, SUITE['comparison_depths']))
    if 'llama.cpp' in sections:
        delay = str(SUITE['cooldown_seconds'])
        runner.run('llama.cpp', 'decode', [bench, '-m', model, '-p', '0', '-n', SUITE['decode_tokens'], '-d', depths,
                   '-r', '3', '--delay', delay, '-fa', 'on', '-o', 'json'])
        runner.run('llama.cpp', 'prompt', [bench, '-m', model, '-p', depths, '-n', '0', '-r', '2', '--delay', delay,
                   '-fa', 'on', '-o', 'json'])

    if 'mlx' in sections:
        for depth, trials in zip(SUITE['comparison_depths'], (3, 2)):
            runner.run('mlx', f'single-{depth}', [mlx['python'], '-m', 'mlx_lm.benchmark', '--model', mlx['model_dir'], '-p', depth,
                       '-g', SUITE['decode_tokens'], '--num-trials', trials, '--delay', SUITE['cooldown_seconds']],
                       env=dict(HF_HOME=mlx['hf_home']))
        runner.run('mlx', f'batch4-{SUITE["comparison_depths"][0]}', [mlx['python'], '-m', 'mlx_lm.benchmark', '--model', mlx['model_dir'],
                   '-p', SUITE['comparison_depths'][0], '-g', SUITE['decode_tokens'], '-b', '4', '--num-trials', '2',
                   '--delay', SUITE['cooldown_seconds']], env=dict(HF_HOME=mlx['hf_home']))

    if 'sustained' in sections:
        # Back to back with no idle: the steady thermal state under continuous load.
        for depth in SUITE['comparison_depths']:
            for i in range(SUITE['sustained_runs']):
                runner.run('sustained', f'expresso-{depth}', bench_run(engine, model, depth, SUITE['decode_cycles'], 0, profile=True), cooled=i == 0)
        if 'llama.cpp' in sections:
            runner.run('sustained', 'llama.cpp-decode', [bench, '-m', model, '-p', '0', '-n', SUITE['decode_tokens'], '-d', depths,
                       '-r', '5', '-fa', 'on', '-o', 'json'])

    environment['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    environment['machine_after'] = dict(power=power_state(), thermal=cmd('pmset', '-g', 'therm'))
    (out / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    subprocess.run([sys.executable, HERE / 'report.py', out, '--model', model], check=True)
    log(f'report: {out / "report.md"}')


if __name__ == '__main__':
    main()
