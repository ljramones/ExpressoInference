"""Phase 3a first profile on the 2b head (the maintainer, 2026-12-13 11:45): generate()'s own GPU time per token (replaces
decode()'s stand-in, design note 1R item 5), the vocab head under its own label, the first tokens after a long prompt
(the post-prefill transient, tracked), and MLX measured in the same session, interleaved (gate protocol, item 4).

Arms, at 4096 then 32768:
  EI   the frozen arm scratch/w7-3-arms/ARM (setup-arm.sh; provenance in arm.json, rechecked here): BenchRun through
       w7-3-step.py's run() (4 decode cycles, 4 generate() cycles, a profiled decode and a profiled generate() cycle,
       then the long-prompt request);
  MLX  ExpressoInference's pinned MLX venv and checkpoint (bench/inputs.json "mlx"): mlx_lm.benchmark -p DEPTH -g 128,
       one trial after its own warm-up.
Per depth: one discarded run of each arm, then 3 ABBA-ordered pairs (EI MLX, MLX EI, EI MLX).
Every run: 90 s cool-down, display off (pmset displaysleepnow), the GPU lock, CI wait, machine samples every 20 s.

usage: profile-campaign.py OUT --arm p3a   (under caffeinate -i -s via profile-campaign.sh; never under the GPU lock)
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('overnight', HERE.parent / 'phase2b/overnight.py')
ov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ov)
w73 = ov.w73

DEPTHS = (4096, 32768)
PAIRS = (('ei', 'mlx'), ('mlx', 'ei'), ('ei', 'mlx'))   # 3 ABBA-ordered pairs (schedule compression, 2026-12-13 11:55)
MLX_PY = Path.home() / '.cache/expresso-bench/mlx-venv/bin/python'
MLX_HF = Path.home() / '.cache/expresso-bench/hf'
MLX_REVISION = '241a666dad6cb93c8ff213d39a7f34a36bf26db4'
MLX_MODEL = MLX_HF / f'hub/models--mlx-community--Meta-Llama-3.1-8B-Instruct-4bit/snapshots/{MLX_REVISION}'
MLX_SAFETENSORS_SHA = '08eff50fa4eb1fe499ead69eaeb4c5177ae82f218da0b55e0e31d7a989debb92'
MLX_PINS = {'mlx==0.32.5', 'mlx-lm==0.32.2'}


def mlx_check():
    if not MLX_PY.exists():
        sys.exit(f'MISSING INPUT: {MLX_PY}')
    frozen = set(subprocess.run([str(MLX_PY), '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.lower().split())
    if not MLX_PINS <= frozen:
        sys.exit(f'MLX venv lacks {MLX_PINS - frozen}')
    if any(r.startswith('torch') for r in frozen):
        sys.exit('torch is installed in the MLX venv: not during a timing campaign')
    st = MLX_MODEL / 'model.safetensors'
    if not st.is_file():
        sys.exit(f'MISSING INPUT: {st}')
    if w73.sha256(st) != MLX_SAFETENSORS_SHA:
        sys.exit('MLX checkpoint is not the pinned one')
    return sorted(r for r in frozen if r.split('==')[0] in ('mlx', 'mlx-lm', 'mlx-metal'))


def run_mlx(depth, d, lock):
    d.mkdir(parents=True, exist_ok=True)
    w73.wait_for_ci()
    time.sleep(w73.COOLDOWN)
    subprocess.run(['pmset', 'displaysleepnow'])
    t0 = time.time()
    cmd = ['python3', lock, '--', str(MLX_PY), '-m', 'mlx_lm.benchmark', '--model', str(MLX_MODEL), '-p', str(depth),
           '-g', str(w73.DECODE), '--num-trials', '1', '--delay', '0']
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, HF_HOME=str(MLX_HF), HF_HUB_OFFLINE='1'))
    rc = r.returncode
    (d / 'stdout.log').write_text(r.stdout + r.stderr)
    trial = re.findall(r'Trial \d+:\s+prompt_tps=([\d.]+), generation_tps=([\d.]+), peak_memory=([\d.]+)', r.stdout + r.stderr)
    rec = dict(exit=rc, started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0)), seconds=round(time.time() - t0),
               power_ok=w73.power(), ci_during_run=w73.ci_running(), sleep_events=w73.sleep_events_since(t0))
    if trial:
        p, g, m = map(float, trial[-1])
        rec.update(prompt_tok_s=p, generation_tok_s=g, peak_memory_gb=m)
    else:   # an unparsed result is a failure, not a silent gap (2026-12-14)
        rec.update(parse_error='no "Trial N: prompt_tps=..., generation_tps=..." line in mlx_lm output')
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--arm', required=True)
    a = ap.parse_args()
    out, arm = a.out, a.arm
    if (out / 'runs.jsonl').exists():
        sys.exit(f'{out}/runs.jsonl exists: move the earlier run aside')
    out.mkdir(parents=True, exist_ok=True)
    base = w73.ARMS_DIR / arm
    arm_json = base / 'arm.json'
    if not arm_json.is_file():
        sys.exit(f'MISSING INPUT: {arm_json} (run setup-arm.sh)')
    info = json.loads(arm_json.read_text())
    if w73.sha256(info['engine_jar']) != info['engine_jar_sha256']:
        sys.exit(f'{arm}: engine jar changed since setup')
    runtime = (base / 'src/target/runtime-cp.txt').read_text().strip().split(':')
    for p in runtime:
        if w73.sha256(p) != info['runtime'][Path(p).name]:
            sys.exit(f'{arm}: runtime jar {p} changed since setup')
    if w73.sha256(base / 'src/bench/fixtures/tokens-32k.csv') != w73.TOKENS_SHA:
        sys.exit('tokens-32k.csv is not PR #5\'s input')
    if w73.sha256(w73.GGUF) != w73.GGUF_SHA:
        sys.exit('model is not PR #5\'s')
    mlx_versions = mlx_check()
    cps = {arm: ':'.join([str(base / 'src/target/bench-classes'), info['engine_jar'], *runtime])}
    w73.MODE[arm] = []
    lock = str(base / 'src/scripts/with-benchmark-lock.py')
    (out / 'environment.json').write_text(json.dumps(dict(
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), arm=info, mlx=dict(versions=mlx_versions, revision=MLX_REVISION,
        safetensors_sha256=MLX_SAFETENSORS_SHA), depths=DEPTHS, pairs=PAIRS, cooldown_s=w73.COOLDOWN,
        run=dict(decode=w73.DECODE, cycles=w73.CYCLES, generation_cycles=w73.GEN_CYCLES, precision=w73.PRECISION),
        notes='Bench environment (Larry, 2026-12-13 10:18): automatic App Store updates off; lock screen and wallpaper a '
              'still image (no Aerial, no screen saver). Display off before every run.',
        sw_vers=ov.sh('sw_vers'), pmset=ov.sh('pmset', '-g'), power_ok=w73.power()), indent=1))
    log = open(out / 'runs.jsonl', 'a')
    n = 0
    for depth in DEPTHS:
        plan = [('warmup', 'ei'), ('warmup', 'mlx')] + [('run', e) for pair in PAIRS for e in pair]
        for kind, engine in plan:
            d = out / f'{n:03d}-{engine}-{depth}-{kind}'
            rec = dict(n=n, kind=kind, engine=engine, depth=depth, dir=d.name)
            try:
                if engine == 'ei':
                    subprocess.run(['pmset', 'displaysleepnow'])   # w73.run cools down first; this keeps it dark
                    r, samples = ov.with_samples(lambda: w73.run(arm, depth, d, out / f'{d.name}.log', cps, lock))
                    s = json.loads((d / 'summary.json').read_text()) if (d / 'summary.json').is_file() else {}
                    r.update(generation=s.get('generation'), decode=s.get('decode'), request=s.get('request'))
                else:
                    r, samples = ov.with_samples(lambda: run_mlx(depth, d, lock))
                rec.update(r, samples=samples)
            except (Exception, SystemExit) as failure:
                rec.update(exit=-1, failed=f'{type(failure).__name__}: {failure}')
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(json.dumps({k: rec.get(k) for k in ('n', 'kind', 'engine', 'depth', 'started', 'exit', 'generation_tok_s',
                                                       'decode_tok_s', 'failed')}), flush=True)
            n += 1
    print('done', flush=True)


if __name__ == '__main__':
    main()
