"""Phase 3 overnight baselines (the maintainer, 2026-12-13 19:50, item 6): fresh llama.cpp b12977 and MLX at 4K and 32K under
the Phase 3 protocol, interleaved with our best arm, the same model files as Phase 1.

Engines:
  ei     the frozen arm scratch/w7-3-arms/ARM with its JVM flags (--flags), BenchRun as in the ladders (ladder-campaign.py's
         run_ei: 4 decode cycles, 4 generate() cycles, profiled cycles, the long-prompt request); the figure is generate()'s
         per-step median.
  llama  Phase 1's oracle build (oracle/llama-cpp.json: b12977, 1579b025, clean tree), llama-bench -m GGUF -p 0 -n 128
         -d DEPTH -r 1 -fa on -o json, the model ExpressoInference measures (667b0c19); its figure is llama-bench's mean
         over the 128 tokens (llama-bench reports no per-step figure).
  mlx    ExpressoInference's pinned MLX venv and checkpoint (bench/inputs.json "mlx"), mlx_lm.benchmark -p DEPTH -g 128,
         one trial after its own warm-up (profile-campaign.py's run_mlx); its figure is mlx_lm's mean generation tok/s.
Per depth: one discarded run of each engine, then ROUNDS rounds; round r runs the engines rotated by r (every engine takes
every slot). Every run: 90 s cool-down, display off, the GPU lock, CI wait, machine samples every 20 s. Under caffeinate
via baselines.sh (runner services stopped, wake assertion, power-state sidecar); never under the GPU lock itself.

usage: baselines-campaign.py OUT --arm ARM [--flags "-D..."] [--rounds 6] [--depths 4096,32768]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


ladder = load('ladder', HERE / 'ladder-campaign.py')
prof = load('profile', HERE / 'profile-campaign.py')
ov, w73 = ladder.ov, ladder.w73
ORACLE = Path.home() / '.cache/expresso-oracle/llama.cpp-1579b0254527'
LLAMA_BENCH = ORACLE / 'src/build/bin/llama-bench'
LLAMA_COMMIT = '1579b02545274244eb159d204218d8dfab37baf0'


def llama_check():
    if not LLAMA_BENCH.is_file():
        sys.exit(f'MISSING INPUT: {LLAMA_BENCH}')
    head = subprocess.run(['git', '-C', str(ORACLE / 'src'), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    st = subprocess.run(['git', '-C', str(ORACLE / 'src'), 'status', '--porcelain'], capture_output=True, text=True)
    if st.returncode != 0:   # a failing git status is an error, never a clean tree (2026-12-14)
        sys.exit(f'llama.cpp oracle: git status failed (exit {st.returncode})')
    dirty = st.stdout.strip()
    if head != LLAMA_COMMIT or dirty:
        sys.exit(f'llama.cpp oracle is not b12977 clean ({head}, {len(dirty.splitlines())} changed paths)')
    return dict(commit=head, bench=str(LLAMA_BENCH), bench_sha256=w73.sha256(LLAMA_BENCH))


def run_llama(depth, d, lock):
    d.mkdir(parents=True, exist_ok=True)
    w73.wait_for_ci()
    time.sleep(w73.COOLDOWN)
    subprocess.run(['pmset', 'displaysleepnow'])
    t0 = time.time()
    cmd = ['python3', lock, '--', str(LLAMA_BENCH), '-m', w73.GGUF, '-p', '0', '-n', str(w73.DECODE), '-d', str(depth),
           '-r', '1', '-fa', 'on', '-o', 'json']
    r = subprocess.run(cmd, capture_output=True, text=True)
    (d / 'stdout.log').write_text(r.stdout + '\n' + r.stderr)
    rec = dict(exit=r.returncode, started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0)), seconds=round(time.time() - t0),
               power_ok=w73.power(), ci_during_run=w73.ci_running(), sleep_events=w73.sleep_events_since(t0))
    try:
        rows = json.loads(r.stdout)
        tg = [x for x in rows if x.get('n_gen', 0) > 0]
        if tg:
            rec.update(generation_tok_s=tg[-1]['avg_ts'], generation_tok_s_sd=tg[-1].get('stddev_ts'),
                       n_depth=tg[-1].get('n_depth'), build_commit=tg[-1].get('build_commit'))
        else:
            rec.update(parse_error='no generation row (n_gen > 0) in llama-bench JSON')
    except (ValueError, KeyError) as e:
        rec.update(parse_error=str(e))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--flags', default='')
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--depths', default='4096,32768')
    a = ap.parse_args()
    out = a.out
    if (out / 'runs.jsonl').exists():
        sys.exit(f'{out}/runs.jsonl exists: move the earlier run aside')
    out.mkdir(parents=True, exist_ok=True)
    if w73.sha256(w73.GGUF) != w73.GGUF_SHA:
        sys.exit('model is not Phase 1\'s (667b0c19)')
    # BASELINES_ENGINES (2026-12-13 22:20): a subset, e.g. llama,mlx for the depth points at 1K and 16K
    engines = [e for e in os.environ.get('BASELINES_ENGINES', 'ei,llama,mlx').split(',') if e]
    cp, info, lock = ladder.arm_classpath(a.arm)
    flags = a.flags.split()
    ei = dict(arm=a.arm, flags=flags, name='ei')
    llama = llama_check() if 'llama' in engines else None
    mlx_versions = prof.mlx_check() if 'mlx' in engines else None
    depths = [int(x) for x in a.depths.split(',')]
    (out / 'environment.json').write_text(json.dumps(dict(
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), arm=info, ei_flags=flags, llama_cpp=llama,
        mlx=dict(versions=mlx_versions, revision=prof.MLX_REVISION, safetensors_sha256=prof.MLX_SAFETENSORS_SHA),
        model=dict(gguf=w73.GGUF, sha256=w73.GGUF_SHA), depths=depths, rounds=a.rounds, engines=engines, cooldown_s=w73.COOLDOWN,
        run=dict(decode=w73.DECODE, cycles=w73.CYCLES, generation_cycles=w73.GEN_CYCLES, precision=w73.PRECISION),
        notes='Phase 3 protocol: display off before every run, engines rotated per round in one session, 90 s cool-down, GPU '
              'lock, CI runner services stopped. Bench environment: App Store auto-updates off; still lock screen.',
        sw_vers=ov.sh('sw_vers'), pmset=ov.sh('pmset', '-g'), power_ok=w73.power()), indent=1))
    log = open(out / 'runs.jsonl', 'a')
    n = 0
    for depth in depths:
        k = len(engines)
        plan = [('warmup', e) for e in engines] + [('run', engines[(r + i) % k]) for r in range(a.rounds) for i in range(k)]
        for idx, (kind, engine) in enumerate(plan):
            rnd = None if kind == 'warmup' else (idx - k) // k
            d = out / f'{n:03d}-{engine}-{depth}-{kind}'
            rec = dict(n=n, kind=kind, round=rnd, engine=engine, depth=depth, dir=d.name)
            try:
                if engine == 'ei':
                    r, samples = ov.with_samples(lambda: ladder.run_ei(ei, depth, d, {a.arm: cp}, lock))
                elif engine == 'llama':
                    r, samples = ov.with_samples(lambda: run_llama(depth, d, lock))
                else:
                    r, samples = ov.with_samples(lambda: prof.run_mlx(depth, d, lock))
                rec.update(r, samples=samples)
            except (Exception, SystemExit) as failure:
                rec.update(exit=-1, failed=f'{type(failure).__name__}: {failure}')
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(json.dumps({k: rec.get(k) for k in ('n', 'kind', 'round', 'engine', 'depth', 'started', 'exit',
                                                       'generation_tok_s', 'failed')}), flush=True)
            n += 1
    print('done', flush=True)


if __name__ == '__main__':
    main()
