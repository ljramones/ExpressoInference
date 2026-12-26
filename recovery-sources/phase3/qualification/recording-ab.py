"""Per-step recording on against off (Larry, 2026-12-14 18:40), for our request path (QualRun, default mode, 4K).

What "recording" is here: the per-step times are the engine's own. Every generate() already awaits each step (it needs the
drawn token), then reads the command buffer's GPU time (DynamisGPU's completion data) and the host time it read the token;
QualRun reads lastGeneration() once after the request. Recording ON (-Dqual.steps=true) reads and writes the 128 GPU step
times and 127 gaps; recording OFF (-Dqual.steps=false) reads only the scalar time to first token. Both read the engine's
count of steps submitted ahead (the session's pipelining counter) once after the request, and report decode_wall_tok_s =
127 / (request wall - TTFT), the same figure in both modes. Neither adds a wait, readback or synchronization per step; the
engine's own per-step bookkeeping is the same in both (it has no switch for it).
Routes (Larry, 23:22): campaign.py's preflight requires expected-routes.json, and every process here is judged on its
route state (QualRun's "routes", read after the request); a difference fails the run. No process here profiles.

  --check   UNTIMED, outside any window (refuses while a timing-window marker exists; waits for CI): one ON and one OFF
            process at 4K, fresh JVMs, no cool-down, no pmset. PASS only if both exit 0 and parse, pipelining is on in both,
            the steps submitted ahead are equal and > 0, and the 128 tokens are identical. Anything else fails (exit 1).
  (timed)   INSIDE a declared timing window (the lead runs it in the ladder window; any window's marker counts and is
            required before every process; this touches neither the marker nor the runner services): N ON and N OFF
            processes interleaved in pairs whose order is drawn from a recorded seed. Every process: CI check, 90 s
            cool-down, display off, covariates, the GPU lock (campaign.py's run_process). The arm's bits-gate record is
            required (the qualification arm). Then display-check.py and the summary (ab-summary.md): both modes' medians of
            decode_wall_tok_s and of the request time, their ratio (ON / OFF), each mode's spread (min-max, % of median),
            the steps submitted ahead (must be equal in every run), the tokens (must be identical), and every exclusion.

usage: recording-ab.py OUT --arm ARM --check
       recording-ab.py OUT --arm ARM [--n 3] [--seed S]
       recording-ab.py OUT --summarize            (re-runs the summary; needs display-check.md/.exit)
"""
import argparse
import importlib.util
import json
import random
import statistics as st
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPTH, NGEN = 4096, 128


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c = load('campaign', HERE / 'campaign.py')


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def spread(v):
    return (max(v) - min(v)) / st.median(v) if v else None


def summarize(out):
    """ab-summary.md from runs.jsonl, display-check.md/.exit and each run's covariates. Exit 2 on a missing input."""
    for f in ('runs.jsonl', 'display-check.md', 'display-check.exit', 'plan.json'):
        if not (out / f).is_file():
            print(f'MISSING INPUT: {out / f}', file=sys.stderr)
            sys.exit(2)
    plan = json.loads((out / 'plan.json').read_text())
    runs = [json.loads(l) for l in open(out / 'runs.jsonl') if l.strip()]
    display = {}
    for line in (out / 'display-check.md').read_text().splitlines():
        f = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(f) == 8 and f[0].isdigit():
            display[int(f[0])] = f[7]
    timed = [r for r in runs if r.get('kind') == 'run']
    for r in timed:
        why = []
        if r.get('exit') != 0 or r.get('failed'):
            why.append(str(r.get('failed') or f'exit {r.get("exit")}')[:140])
        if r.get('ci_during_run') is not False:
            why.append(f'CI during run: {r.get("ci_during_run")}')
        if r.get('sleep_events') is None or r.get('sleep_events'):
            why.append('sleep/wake events')
        if r.get('power_ok') is not True:
            why.append(f'power_ok {r.get("power_ok")}')
        if display.get(r['n']) != 'off':
            why.append(f'display check: {display.get(r["n"], "not in display-check.md")}')
        try:
            cv = json.loads((out / r['dir'] / 'covariates.jsonl').read_text().splitlines()[0])
        except (OSError, ValueError, IndexError):
            cv = None
        if not cv:
            why.append('no covariate snapshot')
        elif cv.get('errors') or cv.get('ci_workers') != 0 or cv.get('powermode') != 2 or cv.get('ac') is not True:
            why.append(f'covariates: errors {cv.get("errors")}, CI workers {cv.get("ci_workers")}, power {cv.get("powermode")}, AC {cv.get("ac")}')
        if not (num(r.get('decode_wall_tok_s')) and r['decode_wall_tok_s'] > 0 and num(r.get('request_ms'))):
            why.append('a figure is missing')
        r['why'] = why
    valid = [r for r in timed if not r['why']]
    aheads = sorted({r.get('ahead_steps') for r in valid})
    hashes = sorted({r.get('tokens_sha256') for r in valid})
    on, off = [r for r in valid if r.get('steps')], [r for r in valid if r.get('steps') is False]
    L = [f'# Recording on against off ({out.parent.name}; Larry, 2026-12-14 18:40)', '',
         f'Our request path, default mode, {DEPTH} tokens, {NGEN} greedy tokens; seed {plan.get("seed")}; {len(timed)} timed processes '
         f'of {sum(1 for p in plan["processes"] if p["kind"] == "run")} planned; display check exit '
         f'{(out / "display-check.exit").read_text().strip()}. Figure: decode_wall_tok_s = 127 / (request wall - time to first token), '
         'the same in both modes.', '',
         '| mode | valid runs | decode tok/s median | spread min–max (% of median) | request ms median | request spread (%) | GPU ms/step median (ON only) |',
         '|---|---:|---:|---|---:|---:|---:|']
    meds = {}
    for name, v in (('recording ON', on), ('recording OFF', off)):
        d = [r['decode_wall_tok_s'] for r in v]
        q = [r['request_ms'] for r in v]
        meds[name] = st.median(d) if d else None
        gpu = [r['step_ms'] for r in v if num(r.get('step_ms'))] if name == 'recording ON' else []
        cells = [f'{meds[name]:.3f}' if d else '—', f'{min(d):.3f}–{max(d):.3f} ({spread(d):.2%})' if d else '—',
                 f'{st.median(q):.1f}' if q else '—', f'{spread(q):.2%}' if q else '—', f'{st.median(gpu):.3f}' if gpu else '—']
        L.append(f'| {name} | {len(v)} | ' + ' | '.join(cells) + ' |')
    ok_ahead = len(aheads) == 1 and num(aheads[0]) and aheads[0] > 0
    ok_tokens = len(hashes) == 1 and hashes[0] is not None
    ratio = meds['recording ON'] / meds['recording OFF'] if meds['recording ON'] and meds['recording OFF'] else None
    sps = [x for x in (spread([r['decode_wall_tok_s'] for r in on]), spread([r['decode_wall_tok_s'] for r in off])) if x is not None]
    L += ['', f'**Ratio ON / OFF of the decode medians: {f"{ratio:.4f}" if ratio else "—"}**'
          + (f' (|ratio − 1| = {abs(ratio - 1):.2%}; the larger within-mode spread is {max(sps):.2%}: '
             f'{"inside" if abs(ratio - 1) <= max(sps) else "OUTSIDE"} it)' if ratio and sps else ''), '',
          f'Steps submitted ahead (the engine\'s pipelining counter): {aheads} in the valid runs: '
          f'**{"equal and > 0 (pipelining engaged, unchanged)" if ok_ahead else "NOT equal or not engaged: FAIL"}**.',
          f'Tokens: {len(hashes)} distinct hash(es) among the valid runs: **{"identical" if ok_tokens else "NOT identical: FAIL"}**.',
          f'Every planned run valid: **{"yes" if len(valid) == len(timed) == sum(1 for p in plan["processes"] if p["kind"] == "run") else "NO"}**.', '',
          '## Runs', '', '| n | pair | mode | start | decode tok/s | request ms | ahead | valid / why |', '|---:|---:|---|---|---:|---:|---:|---|']
    for r in timed:
        dt, rq = r.get('decode_wall_tok_s'), r.get('request_ms')
        L.append(f'| {r["n"]} | {r.get("round")} | {"ON" if r.get("steps") else "OFF"} | {str(r.get("started", ""))[11:19]} | '
                 + (f'{dt:.3f}' if num(dt) else str(dt)) + ' | ' + (f'{rq:.1f}' if num(rq) else str(rq))
                 + f' | {r.get("ahead_steps")} | ' + ('valid' if not r['why'] else '; '.join(r['why'])) + ' |')
    (out / 'ab-summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0 if ok_ahead and ok_tokens and on and off else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--arm')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--seed', type=int, default=None)
    a = ap.parse_args()
    out = a.out.resolve() / 'campaign'
    if a.summarize:
        sys.exit(summarize(out))
    if not a.arm:
        sys.exit('--arm is required')
    if a.check:
        try:
            c.refuse_if_window()   # untimed: never while a timing window is active (the 18:15 rule)
        except SystemExit as e:
            print(e, file=sys.stderr)
            sys.exit(1)
    elif not c.MARKER.exists():
        print('REFUSED: timed runs only inside a declared timing window (no timing-window marker exists)', file=sys.stderr)
        sys.exit(1)
    if (out / 'runs.jsonl').exists():
        sys.exit(f'{out}/runs.jsonl exists: move the earlier run aside')
    seed = a.seed if a.seed is not None else int(time.time()) % 1_000_000
    rng = random.Random(seed)
    if a.check:
        plan = [dict(kind='check', engine='ei', steps=True, ref=False), dict(kind='check', engine='ei', steps=False, ref=False)]
    else:
        plan = []
        for i in range(a.n):
            pair = [True, False] if rng.random() < 0.5 else [False, True]
            plan += [dict(kind='run', engine='ei', steps=s, ref=False, round=i) for s in pair]
    for i, p in enumerate(plan):
        p.update(n=i, depth=DEPTH, ngen=NGEN, telemetry=False)
        p.setdefault('round', 0)
    est = sum((0 if a.check else c.COOLDOWN + c.DISPLAY_S) + c.OVERHEAD_S + c.ENGINE_S[('ei', DEPTH)] - c.REF_CYCLES_S[DEPTH] for _ in plan)
    print(f'recording {"CHECK (untimed)" if a.check else "A/B (timed)"}: seed {seed}, {len(plan)} processes '
          f'({", ".join(("ON" if p["steps"] else "OFF") for p in plan)}), estimated {est / 60:.1f} min', flush=True)
    ns = types.SimpleNamespace(arm=a.arm, smoke=a.check, reference_only=False, smoke_flags='', depth=DEPTH, ei_eog='stop',
                               cooldown=0 if a.check else c.COOLDOWN, out=out, dry_run=False)
    if not a.check:
        c.WINDOW_ANY = True   # inside the lead's declared window (any marker), required before every process
    try:
        ctx = c.checks(ns, smoke=a.check)   # the timed mode needs the arm's bits-gate record; the check reports it
        ctx['prompt'] = c.prompt_check(DEPTH)   # 4K in both modes (checks() picks the smoke prompt when smoke is set)
    except c.Refused as e:
        print(f'REFUSED: {e}', file=sys.stderr)
        sys.exit(1)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'plan.json').write_text(json.dumps(dict(seed=seed, check=a.check, depth=DEPTH, ngen=NGEN, processes=plan), indent=1))
    (out / 'environment.json').write_text(json.dumps(dict(started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), arm=dict(dir=str(ctx['arm_dir']), **ctx['arm']),
                                                          gate=ctx['gate'].get('record') if ctx['gate']['ok'] else dict(not_met=ctx['gate']['reason']),
                                                          ei_flags=ctx['flags'], prompt=str(ctx['prompt']['ids']),
                                                          expected_routes=ctx['routes_sha256']), indent=1))
    expect = dict(depth=DEPTH, ngen=NGEN, prompt_sha=ctx['prompt']['ids_sha256'], references={'ei': None}, routes=ctx['routes'],
                  ei_props=lambda p: c.ei_properties(ctx['flags'], p['engine'], ns, p['kind'], p.get('steps'), p.get('ref')))
    h = c.helpers()
    log = open(out / 'runs.jsonl', 'a')
    for p in plan:
        d = out / f'{p["n"]:03d}-ei-{"on" if p["steps"] else "off"}-{p["kind"]}'
        rec = dict(n=p['n'], kind=p['kind'], engine='ei', arm_name='EI default', steps=p['steps'], round=p['round'], depth=DEPTH, dir=d.name)
        if a.check and c.MARKER.exists():
            rec.update(exit=-1, failed='a timing window opened: stopped')
        else:
            try:
                r, samples = h['ov'].with_samples(lambda: c.run_process(p, d, ctx, ns, expect))
                rec.update(r, samples=samples)
            except (Exception, SystemExit) as failure:
                rec.update(exit=-1, failed=f'{type(failure).__name__}: {failure}')
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(json.dumps({k: rec.get(k) for k in ('n', 'steps', 'started', 'seconds', 'exit', 'gen_tokens', 'ahead_steps', 'decode_wall_tok_s',
                                                   'request_ms', 'failed')}), flush=True)
    log.close()
    if a.check:
        rows = [json.loads(l) for l in open(out / 'runs.jsonl') if l.strip()]
        why = []
        for r in rows:
            if r.get('exit') != 0 or r.get('failed'):
                why.append(f'process {r["n"]} ({"ON" if r["steps"] else "OFF"}): {str(r.get("failed") or r.get("exit"))[:150]}')
        if not why:
            aheads = [r.get('ahead_steps') for r in rows]
            if len(set(aheads)) != 1 or not num(aheads[0]) or aheads[0] <= 0:
                why.append(f'steps submitted ahead ON {aheads[0]}, OFF {aheads[1]}: not equal and > 0')
            if any(r.get('pipelining') != 'true' for r in rows):
                why.append(f'pipelining {[r.get("pipelining") for r in rows]}')
            if len({r.get('tokens_sha256') for r in rows}) != 1:
                why.append('tokens differ between ON and OFF')
            if any(r.get('gen_tokens') != NGEN for r in rows):
                why.append('a run did not generate 128 tokens')
        verdict = dict(check='recording on vs off: pipelining and steps submitted ahead', pass_=not why, why=why,
                       ahead_steps={('ON' if r['steps'] else 'OFF'): r.get('ahead_steps') for r in rows},
                       pipelining={('ON' if r['steps'] else 'OFF'): r.get('pipelining') for r in rows},
                       tokens_sha256={('ON' if r['steps'] else 'OFF'): r.get('tokens_sha256') for r in rows},
                       gate=('met' if ctx['gate']['ok'] else 'not met (untimed check: reported only)'))
        (out / 'check.json').write_text(json.dumps(verdict, indent=1) + '\n')
        print(('RECORDING CHECK PASS: ' if not why else 'RECORDING CHECK FAIL: ') +
              (f'pipelining on in both; steps submitted ahead ON {verdict["ahead_steps"]["ON"]} = OFF {verdict["ahead_steps"]["OFF"]}; '
               f'tokens identical' if not why else '; '.join(why)), flush=True)
        sys.exit(0 if not why else 1)
    # timed: the display check (its exit status kept), then the summary
    dc = subprocess.run([sys.executable, str(c.DISPLAY_CHECK), str(out)], capture_output=True, text=True)
    (out / 'display-check.exit').write_text(f'{dc.returncode}\n')
    sys.exit(summarize(out))


if __name__ == '__main__':
    main()
