"""Phase 3 slow-state probe window (the maintainer, 2026-12-14 09:55, 10:00, 10:30, 10:40): the campaign executor that
state-probe.sh runs under caffeinate with the CI runner services stopped. Never run it under the GPU lock itself: every
process takes the lock.

Key question (10:40): is the slow state an artifact of the profiled cycles BenchRun runs right before its request?
Processes (each a fresh JVM or tool process; the order is drawn from a recorded seed):
  ei-p   StateProbe at 4096 (frozen arm p3-norm, -Dexpresso.fusedQkv=true, KV opened at depth + 1088). Every request is
         preceded by BenchRun's order (.p): a PROFILED decode() cycle, then a PROFILED generate() cycle, then
         truncate(0) and the request. Cells: REF, then CTRL.p first (request 1 of the JVM, the token reference), then the
         rest shuffled (more CTRL.p; the dose cell CTRL.p.g10000, a 10 s idle between the profiled cycles and the
         request; CTRL.p.k3 / .k10, 3 and 10 back-to-back prefills; CTRL.p.n1024, 1,024 tokens; the arms D G W CAN E F),
         REF in the middle and last.
  ei-u   the same at 4096 with NO profiled cycle anywhere in the JVM: CTRL.u only (the same two cycles, unprofiled, then
         the request), REF first, mid, last. ei-p and ei-u processes alternate.
  ei-d   CTRL.p at 1024, 8192 and 16384, one process each (prefill duration by length).
  llama  llama-bench (Phase 1 oracle b12977) -m GGUF -p 0 -n 128 -d 4096 -r 1 --no-warmup -fa on -o json: one fresh depth
         prefill, the KV state saved (llama_state_seq_get_data, even with -r 1), then the timed tg128.
  mlx    mlx_fresh.py (pinned venv and checkpoint): one stream_generate with no warm-up, 4096-token random prompt
         (benchmark.py's), 128 or 1,024 tokens with per-token stamps.
Telemetry: macmon at 100 ms on half of every arm's cells (.t, drawn per cell; StateProbe starts and stops it), and on half
of the llama.cpp and MLX processes (campaign sidecar). The powermetrics validation (.v: exactly
`sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 -n 600 > powermetrics.txt`, 60 s over a CTRL.p request and
the cells after it, macmon kept on) runs once, in the first ei-p process, only if `sudo -n -l` allows that command.
Every process: CI wait, 90 s cool-down, display off (pmset displaysleepnow, only while the timing-window marker exists and
never in --smoke: the maintainer, 13:40), the GPU lock, machine samples every 20 s,
power and sleep checks. Per-request covariates (covariates.py: thermal state, pmset therm, power, load, memory, CI workers,
top processes): StateProbe takes one per cell; campaign.py one before each llama.cpp/MLX process. OUT/STOP-state-probe (or phase3/STOP-state-probe) skips every process not yet started.

usage: campaign.py OUT [--seed N] [--plan-only] [--dry-run] [--smoke] [--short] [--cooldown S] [--only KINDS]
  --plan-only  prints the plan and its estimated duration (no checks, nothing hashed or run).
  --dry-run    also runs every input and provenance check; runs nothing on the GPU.
  --smoke      a tiny plan at short depths (driver and summary test; no cool-down unless --cooldown). It waits for CI too:
               no local GPU run while CI's GPU jobs run (the maintainer, 12:40).
"""
import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
W = P3.parent

ARM = 'p3-norm'
FLAGS = ['-Dexpresso.fusedQkv=true']
LOCK = W / 'scratch/w7-3-arms/v020/src/scripts/with-benchmark-lock.py'
TELEMETRY = HERE / 'telemetry.py'
MLX_FRESH = HERE / 'mlx_fresh.py'
CLASSES = HERE / 'classes'
COVARIATES = HERE / 'covariates.py'
PROBE_PROPS = ['-Dprobe.fmaWorkIters=36000', f'-Dprobe.telemetry={TELEMETRY}', f'-Dprobe.covariates={COVARIATES}',
               f'-Dprobe.python={sys.executable}']

# ---- the window plan (README: what was cut to fit ~90 min)
MAIN_DEPTH = 4096
KEY_REPS = 50                       # CTRL.p (BenchRun order) and CTRL.u (no profiled cycle in the JVM), each
P_PROCS = U_PROCS = 5               # alternating; 10 key requests per process
P_EXTRA = [('CTRL.p.g10000', 6), ('CTRL.p.k3', 3), ('CTRL.p.k10', 2), ('CTRL.p.n1024', 4),
           ('D.p', 6), ('G.p', 6), ('W.p', 6), ('CAN.p', 6), ('E.p', 4), ('F.p', 4)]
DEPTHS = [(1024, 6), (8192, 4), (16384, 3)]
LLAMA_RUNS = 6
MLX_RUNS = [(128, 4), (1024, 2)]

# ---- duration model, seconds (4K from the 2026-12-14 smokes, 11:54 run; the rest scaled from BenchRun's figures)
PREFILL_S = {512: 0.7, 1024: 1.4, 4096: 6.2, 8192: 13.3, 16384: 29.5}
STEP_S = {512: 0.0125, 1024: 0.0127, 4096: 0.0135, 8192: 0.0150, 16384: 0.0177}
PREFIX_S = {'p': 2 * 128 * 1.25, 'u': 2 * 128 * 1.17}     # x STEP_S: profiled / unprofiled decode() + generate() cycles (smoke: 4.1 / 3.9 s at 4K)
JVM_LOAD_S, CELL_HOST_S, TELE_S, DISPLAY_S = 21.0, 0.05, 0.55, 2.0
LLAMA_S, MLX_BASE_S, MLX_STEP_S = 14.0, 13.0, 0.0113


def mods(spec):
    f = spec.split('.')
    m = dict(arm=f[0], k=1, n=128, prefix='-', gap=0, tele=False)
    for x in f[1:]:
        if x in ('p', 'u'):
            m['prefix'] = x
        elif x in ('t', 'v'):
            m['tele'] = True
        elif x[0] in 'kng' and x[1:].isdigit():
            m[{'k': 'k', 'n': 'n', 'g': 'gap'}[x[0]]] = int(x[1:])
    return m


def cell_seconds(spec, depth):
    m = mods(spec)
    t = TELE_S if m['tele'] else 0
    if m['arm'] == 'REF':
        return 2 * 128 * STEP_S[depth] + CELL_HOST_S + t
    pre = PREFIX_S[m['prefix']] * STEP_S[depth] if m['prefix'] != '-' else 0
    extra = {'D': 0.5, 'E': 0.1, 'F': 0.1, 'G': 0.02, 'CAN': 0.02, 'W': 0.02}.get(m['arm'], 0)
    return pre + m['gap'] / 1000 + m['k'] * PREFILL_S[depth] + m['n'] * STEP_S[depth] + CELL_HOST_S + extra + t


def process_seconds(p, cooldown):
    if p['kind'].startswith('ei'):
        d = p['depth']
        return cooldown + DISPLAY_S + JVM_LOAD_S + 0.6 + PREFILL_S[d] + sum(cell_seconds(c, d) for c in p['cells'])
    if p['kind'] == 'llama':
        return cooldown + DISPLAY_S + LLAMA_S
    return cooldown + DISPLAY_S + MLX_BASE_S + p['gen'] * MLX_STEP_S


def with_telemetry(rng, specs):
    """Half of each arm's cells (by spec) get .t, drawn at random."""
    out, by = list(specs), {}
    for i, s in enumerate(specs):
        by.setdefault(s, []).append(i)
    for s, idx in by.items():
        on = rng.sample(idx, len(idx) // 2 + (rng.random() < 0.5 if len(idx) % 2 else 0))
        for i in on:
            out[i] = s + '.t'
    return out


def ei_cells(rng, first, rest):
    """REF, the first request (fixed), the rest shuffled with REF in the middle, REF last."""
    rng.shuffle(rest)
    h = len(rest) // 2
    return ['REF', first] + rest[:h] + ['REF'] + rest[h:] + ['REF']


SHORT = dict(key_reps=24, procs=3, extra=[], depths=[], llama=2, mlx=[(128, 2)])   # ~30 min: the key comparison only


def make_plan(seed, smoke=False, short=False):
    rng = random.Random(seed)
    procs = []
    global KEY_REPS, P_PROCS, U_PROCS, P_EXTRA, DEPTHS, LLAMA_RUNS, MLX_RUNS
    if short:
        KEY_REPS, P_PROCS, U_PROCS, P_EXTRA, DEPTHS, LLAMA_RUNS, MLX_RUNS = (SHORT['key_reps'], SHORT['procs'], SHORT['procs'], SHORT['extra'],
                                                                           SHORT['depths'], SHORT['llama'], SHORT['mlx'])
    if smoke:
        cells = with_telemetry(rng, ['CTRL.p', 'D.p', 'G.p', 'W.p', 'CAN.p', 'E.p', 'F.p', 'CTRL.p.g2000', 'CTRL.p.n300', 'CTRL.p.k2'])
        procs.append(dict(kind='ei-p', depth=512, cells=ei_cells(rng, 'CTRL.p.v', cells), telemetry=False))
        procs.append(dict(kind='ei-u', depth=512, cells=ei_cells(rng, 'CTRL.u', ['CTRL.u.t', 'CTRL.u']), telemetry=False))
        procs.append(dict(kind='llama', depth=512, telemetry=True))
        procs.append(dict(kind='mlx', depth=512, gen=128, telemetry=True))
    else:
        # key cells: KEY_REPS of each, as evenly as possible over their processes, half with telemetry
        key_p = with_telemetry(rng, ['CTRL.p'] * KEY_REPS)
        key_u = with_telemetry(rng, ['CTRL.u'] * KEY_REPS)
        rng.shuffle(key_p)
        rng.shuffle(key_u)
        extra = with_telemetry(rng, [s for s, n in P_EXTRA for _ in range(n)])
        rng.shuffle(extra)
        pp = [dict(kind='ei-p', depth=MAIN_DEPTH, key=key_p[i::P_PROCS], extra=extra[i::P_PROCS]) for i in range(P_PROCS)]
        uu = [dict(kind='ei-u', depth=MAIN_DEPTH, key=key_u[i::U_PROCS], extra=[]) for i in range(U_PROCS)]
        for p in pp + uu:
            p['cells'] = ei_cells(rng, p['key'][0], p['key'][1:] + p['extra'])
            p['telemetry'] = False
            del p['key'], p['extra']
        main = []
        start_p = rng.random() < 0.5
        for i in range(max(P_PROCS, U_PROCS)):
            pair = ([pp[i]] if i < P_PROCS else []) + ([uu[i]] if i < U_PROCS else [])
            main += pair if start_p else pair[::-1]
        others = []
        for d, n in DEPTHS:
            others.append(dict(kind='ei-d', depth=d, cells=ei_cells(rng, 'CTRL.p', with_telemetry(rng, ['CTRL.p'] * (n - 1))), telemetry=False))
        tl = [True, False] * (LLAMA_RUNS // 2) + [True] * (LLAMA_RUNS % 2)
        rng.shuffle(tl)
        others += [dict(kind='llama', depth=MAIN_DEPTH, telemetry=t) for t in tl]
        mlx = [g for g, n in MLX_RUNS for _ in range(n)]
        tm = [True, False] * (len(mlx) // 2) + [True] * (len(mlx) % 2)
        rng.shuffle(tm)
        others += [dict(kind='mlx', depth=MAIN_DEPTH, gen=g, telemetry=t) for g, t in zip(mlx, tm)]
        rng.shuffle(others)
        # the others go into random gaps of the alternating main sequence (which keeps its order)
        slots = sorted(rng.choices(range(len(main) + 1), k=len(others)))
        procs, j = [], 0
        for i in range(len(main) + 1):
            while j < len(others) and slots[j] == i:
                procs.append(others[j])
                j += 1
            if i < len(main):
                procs.append(main[i])
        # the powermetrics validation rides on the first ei-p process's first request
        first = next(p for p in procs if p['kind'] == 'ei-p')
        first['cells'][1] = 'CTRL.p.v'
        first['validation'] = True
    for i, p in enumerate(procs):
        p['n'] = i
        p.setdefault('validation', False)
    return procs


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def checks():
    base = load('baselines', P3 / 'baselines-campaign.py')
    w73 = base.w73
    if w73.sha256(w73.GGUF) != w73.GGUF_SHA:
        sys.exit('model is not Phase 1\'s (667b0c19)')
    for f in (LOCK, TELEMETRY, MLX_FRESH, COVARIATES, HERE / 'thermalstate', Path('/opt/homebrew/bin/macmon'), Path(sys.executable)):
        if not Path(f).is_file():
            sys.exit(f'MISSING INPUT: {f}')
    cp, info, _ = base.ladder.arm_classpath(ARM)   # the frozen arm's provenance (jar and runtime hashes, tokens)
    for f in ('StateProbe.class', 'StateProbe$Kernels.class', 'StateProbe$Probe.class', 'StateProbe$Tele.class'):
        if not (CLASSES / f).is_file():
            sys.exit(f'MISSING INPUT: {CLASSES / f} (compile StateProbe.java)')
    probe = dict(source_sha256=w73.sha256(HERE / 'StateProbe.java'),
                 classes_sha256={f.name: w73.sha256(f) for f in sorted(CLASSES.glob('*.class'))})
    cp = ':'.join([str(CLASSES), info['engine_jar'], *cp.split(':')[2:]])
    llama = base.llama_check()
    mlx_versions = base.prof.mlx_check()
    sudo = subprocess.run(['python3', str(TELEMETRY), 'sudo-check'], capture_output=True, text=True)
    return base, cp, info, probe, llama, mlx_versions, sudo.returncode == 0, sudo.stdout.strip()


def parse_result(p, d, stdout, rc):
    """The run's figures from its output; fail closed (the maintainer, 12:55): a missing or unparsed result sets parse_error
    and failed, never a run without a figure."""
    rec = {}
    if p['kind'] == 'llama':
        try:
            rows = json.loads(stdout)
            tg = [x for x in rows if x.get('n_gen', 0) > 0]
            if not tg or not tg[-1].get('avg_ts'):
                raise ValueError(f'no tg row with avg_ts in llama-bench\'s JSON ({len(rows)} rows)')
            rec.update(generation_tok_s=tg[-1]['avg_ts'], samples_ns=tg[-1].get('samples_ns'), n_depth=tg[-1].get('n_depth'),
                       build_commit=tg[-1].get('build_commit'))
            if tg[-1].get('n_depth') != p['depth'] or tg[-1].get('n_gen') != 128:
                raise ValueError(f'llama-bench ran n_depth {tg[-1].get("n_depth")}, n_gen {tg[-1].get("n_gen")}')
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            rec.update(parse_error=str(e))
    elif p['kind'] == 'mlx':
        f = d / 'result.json'
        try:
            res = json.loads(f.read_text())
            if not res.get('generation_tps') or res.get('generation_tokens') != p['gen'] or not res.get('gaps_ms'):
                raise ValueError(f'result.json incomplete: {res.get("generation_tokens")} tokens, tps {res.get("generation_tps")}')
            rec.update(generation_tok_s=res['generation_tps'], prompt_tok_s=res.get('prompt_tps'), gap_p50_ms=res.get('gap_p50_ms'),
                       tokens_hash=res.get('tokens_hash'))
        except (OSError, ValueError, KeyError, TypeError) as e:
            rec.update(parse_error=f'{type(e).__name__}: {e}')
    else:
        f = d / 'cells.csv'
        written = max(0, len(f.read_text().splitlines()) - 1) if f.is_file() else 0
        rec.update(cells_written=written, probe_complete='PROBE_COMPLETE' in stdout)
        if written != len(p['cells']) or not rec['probe_complete'] or not (d / 'summary.json').is_file():
            rec.update(parse_error=f'{written} of {len(p["cells"])} cells written, PROBE_COMPLETE {rec["probe_complete"]}, '
                                   f'summary.json {(d / "summary.json").is_file()}')
    if rc != 0 or rec.get('parse_error'):
        rec['failed'] = rec.get('parse_error') or f'exit {rc}'
    return rec


MARKER = Path(os.environ.get('STATE_PROBE_MARKER', str(P3 / 'timing-window-active')))


def display_off(smoke):
    """pmset displaysleepnow only inside a declared timing window (its marker exists) and never in a smoke run (the
    maintainer, 2026-12-14 13:40: he works on the Mac between windows). Returns whether it ran; a run without it fails the
    display check (display-check.py), so the summary excludes it."""
    if smoke or not MARKER.exists():
        return False
    subprocess.run(['pmset', 'displaysleepnow'])
    return True


def run_process(base, p, d, cp, cooldown, smoke=False):
    w73, prof = base.w73, base.prof
    if not w73.power():
        raise SystemExit('not on AC in High Power mode')
    ci_wait = w73.wait_for_ci()
    time.sleep(cooldown)
    display_requested = display_off(smoke)
    time.sleep(DISPLAY_S if display_requested else 0)
    d.mkdir(parents=True, exist_ok=True)
    env, cwd = None, None
    if p['kind'].startswith('ei'):
        cmd = ['java', '--enable-native-access=ALL-UNNAMED', '-Xmx10g', *FLAGS, *PROBE_PROPS, '-cp', cp, 'StateProbe', w73.GGUF,
               str(w73.ARMS_DIR / ARM / 'src/bench/fixtures/tokens-32k.csv'), str(p['depth']), ','.join(p['cells']), str(d)]
        cwd = w73.ARMS_DIR / ARM / 'src'
    elif p['kind'] == 'llama':
        cmd = [str(base.LLAMA_BENCH), '-m', w73.GGUF, '-p', '0', '-n', '128', '-d', str(p['depth']), '-r', '1', '--no-warmup',
               '-fa', 'on', '-o', 'json']
    else:
        cmd = [str(prof.MLX_PY), str(MLX_FRESH), '--model', str(prof.MLX_MODEL), '-p', str(p['depth']), '-g', str(p['gen']),
               '--out', str(d / 'result.json')]
        env = dict(os.environ, HF_HOME=str(prof.MLX_HF), HF_HUB_OFFLINE='1')
    if not p['kind'].startswith('ei'):   # per-request covariates (StateProbe takes its own per cell)
        subprocess.run([sys.executable, str(COVARIATES), str(d / 'covariates.jsonl'), p['kind']])
    side = None
    if p['telemetry']:   # llama.cpp and MLX: macmon over the whole process
        side = subprocess.Popen(['python3', str(TELEMETRY), 'macmon', str(d / 'macmon.jsonl'), '100'])
        time.sleep(0.5)
    t0 = time.time()
    try:
        r = subprocess.run(['python3', str(LOCK), '--', *cmd], capture_output=True, text=True, env=env, cwd=cwd)
    finally:
        seconds = time.time() - t0
        if side:
            time.sleep(0.5)
            side.terminate()
            try:
                side.wait(timeout=10)
            except subprocess.TimeoutExpired:
                side.kill()
    rc = r.returncode
    (d / 'stdout.log').write_text(r.stdout + '\n' + r.stderr)
    rec = dict(exit=rc, started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0)), started_epoch_ms=round(t0 * 1000),
               seconds=round(seconds, 1), ci_wait_s=ci_wait, display_off_requested=display_requested, command=cmd, power_ok=w73.power(),
               ci_during_run=w73.ci_running(),
               sleep_events=w73.sleep_events_since(t0))
    rec.update(parse_result(p, d, r.stdout, rc))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--cooldown', type=float, default=None)
    ap.add_argument('--short', action='store_true', help='the ~30 min plan: CTRL.p and CTRL.u only (24 each), 2 llama, 2 MLX')
    ap.add_argument('--only', default='', help='comma list of process kinds to keep (e.g. llama,mlx); numbering is the full plan\'s')
    a = ap.parse_args()
    out = a.out
    seed = a.seed if a.seed is not None else int(time.time()) % 1_000_000
    cooldown = a.cooldown if a.cooldown is not None else (0 if a.smoke else 90)
    plan = make_plan(seed, a.smoke, a.short)
    if a.only:
        plan = [p for p in plan if p['kind'] in a.only.split(',')]
    est = sum(process_seconds(p, cooldown) for p in plan)
    kinds = {}
    for p in plan:
        k = kinds.setdefault(p['kind'], [0, 0.0, 0])
        k[0] += 1
        k[1] += process_seconds(p, cooldown)
        k[2] += sum(1 for c in p.get('cells', []) if c != 'REF')
    print(f'plan: seed {seed}, {len(plan)} processes, estimated {est / 60:.1f} min (cool-downs {len(plan) * cooldown / 60:.1f} min): ' +
          ', '.join(f'{k} {n} ({s / 60:.1f} min, {c} requests)' for k, (n, s, c) in kinds.items()), flush=True)
    counts = {}
    for p in plan:
        for c in p.get('cells', []):
            base_spec = '.'.join(x for x in c.split('.') if x not in ('t', 'v'))
            counts[(p['depth'], base_spec)] = counts.get((p['depth'], base_spec), 0) + 1
    print('requests per cell: ' + ', '.join(f'{s}@{d}: {n}' for (d, s), n in sorted(counts.items()) if s != 'REF'), flush=True)
    if a.plan_only or a.dry_run:
        for p in plan:
            print(json.dumps({k: p[k] for k in ('n', 'kind', 'depth', 'telemetry') if k in p} |
                             dict(requests=sum(1 for c in p.get('cells', []) if c != 'REF'), gen=p.get('gen'),
                                  est_s=round(process_seconds(p, cooldown)), first=p.get('cells', ['', ''])[1:2])))
        if a.plan_only:
            return
    if not a.dry_run and (out / 'runs.jsonl').exists():
        sys.exit(f'{out}/runs.jsonl exists: move the earlier run aside')
    base, cp, info, probe, llama, mlx_versions, pm_ok, sudo_msg = checks()
    print(f'powermetrics validation: {"on" if pm_ok else "skipped"} ({sudo_msg})', flush=True)
    if not pm_ok:   # no validation: the .v cell runs as a plain .t cell
        for p in plan:
            if 'cells' in p:
                p['cells'] = [c.replace('.v', '.t') for c in p['cells']]
            p['validation'] = False
    if a.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / 'plan.json').write_text(json.dumps(dict(seed=seed, smoke=a.smoke, short=a.short, cooldown_s=cooldown, estimated_s=round(est),
                                                   powermetrics=pm_ok, processes=plan), indent=1))
    w73, ov = base.w73, base.ov
    (out / 'environment.json').write_text(json.dumps(dict(
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), seed=seed, arm=info, ei_flags=FLAGS, probe_props=PROBE_PROPS, probe=probe,
        llama_cpp=llama, mlx=dict(versions=mlx_versions, revision=base.prof.MLX_REVISION, safetensors_sha256=base.prof.MLX_SAFETENSORS_SHA),
        model=dict(gguf=w73.GGUF, sha256=w73.GGUF_SHA), powermetrics_validation=pm_ok, sudo_check=sudo_msg,
        notes='Slow-state probe (the maintainer, 2026-12-14 09:55/10:00/10:30/10:40). Display off before every process, 90 s '
              'cool-down, GPU lock per process, CI runner services stopped, macmon on half of every arm\'s cells.',
        sw_vers=ov.sh('sw_vers'), pmset=ov.sh('pmset', '-g'), power_ok=w73.power()), indent=1))
    log = open(out / 'runs.jsonl', 'a')
    for p in plan:
        name = f'{p["kind"]}-{p["depth"]}' + (f'-g{p["gen"]}' if p['kind'] == 'mlx' else '')
        d = out / f'{p["n"]:03d}-{name}'
        rec = dict(n=p['n'], kind='run', engine=p['kind'], depth=p['depth'], telemetry=p['telemetry'], validation=p['validation'],
                   gen=p.get('gen'), cells=p.get('cells'), dir=d.name)
        if (P3 / 'STOP-state-probe').exists() or (out / 'STOP-state-probe').exists():
            rec.update(exit=-1, failed='skipped: STOP-state-probe exists')
        else:
            try:
                r, samples = ov.with_samples(lambda: run_process(base, p, d, cp, cooldown, a.smoke))
                rec.update(r, samples=samples)
            except (Exception, SystemExit) as failure:
                rec.update(exit=-1, failed=f'{type(failure).__name__}: {failure}')
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(json.dumps({k: rec.get(k) for k in ('n', 'engine', 'depth', 'started', 'seconds', 'exit', 'cells_written',
                                                   'generation_tok_s', 'failed')}), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
