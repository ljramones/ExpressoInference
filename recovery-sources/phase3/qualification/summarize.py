"""Phase 3 qualification summary (the maintainer's approved protocol, 2026-12-14 17:25; design note sections 17 and 19).
Reads one window's OUT/campaign (campaign.py: plan.json, environment.json, runs.jsonl, one directory per process;
qualify.sh: display-check.md and display-check.exit) and writes OUT/campaign/summary.md (also printed) and runs.csv.

A SMOKE or reference-only campaign is never summarized (exit 3). A missing input file is a hard error (exit 2, "MISSING
INPUT: path"), and so is a run that claims success without its covariate snapshot.

Validity (fails closed; every excluded run is listed with its reasons): exit 0, no failure or parse error, no CI job
during the run (an unknown counts as one), no sleep or wake event, AC + High Power after the run, the covariate snapshot
present with no error, 0 CI workers, power mode 2 and AC; macmon's output present when planned; the display check's
verdict "off"; the engine-reported prompt count equal to the depth; exactly NGEN generated tokens; ours: the tokens equal
the reference process's, and the route state as expected-routes.json says (campaign.py's routes_as_expected).
Routes (Larry, 2026-12-14 23:22): per arm, the timed runs with routes as expected / total, the references' state and
labels per step, and every difference. runs.csv records each run's route state.

Figures, per engine, over its valid runs (each engine's own figure):
  decode rate   llama.cpp: eval tok/s (NGEN - 1 runs over its eval time); MLX: mlx_lm's generation_tps; ours: generate()'s
                decode tok/s straight after the prefill (NGEN - 1 tokens over the gaps after the first token).
  per-step time llama.cpp: eval ms per run; MLX: the median gap between tokens; ours: the median GPU ms per decode step
                (the probe's rule), with the median wall gap beside it.
  prompt eval   prompt tok/s (llama.cpp: prompt eval; MLX: prompt_tps; ours: DEPTH over the time to first token).
  complete request  llama.cpp: prompt eval + eval + sampling; MLX and ours: the request's wall time to its last token.
  sampling      llama.cpp's sampling time per token; MLX doesn't expose it; ours draws on the device inside each step.
Slow (approved item 4, one rule for every engine): per-step time > 1.08 x that engine's fast level at this depth, the fast
level being the median of its lowest quarter (at least 3 runs). Ours also: the REF rule (request GPU ms / the process's
REF cycle > 1.05) and the same 1.08 rule on the wall gap. Per-state medians; slow rates with Wilson 95% intervals.
D8: ours fast-exact against default on decode: passes if fast exact's per-token time is within 15% of default's.
Ours per step (supplementary, Larry 18:35; the tier is judged on the registered metric only): every timed process's 128
GPU step times and 127 wall gaps (request.json; all in ei-steps.csv). Step 0 is the prompt's last pass, which draws the
first token; decode steps 1-127 draw tokens 1-127. Early = decode steps 1-16, late = 17-127: per run the median of each
part and their ratio, then per arm the median across valid runs (and the ratio's range), GPU and wall; MLX's wall gaps
beside them. A missing or short series (fewer than 128 GPU steps or 127 gaps, or any unparsed value) makes the run invalid.
Parity (section 17; floor = 498.7 GB/s over bytes per token at the mean decode position): llama.cpp parity (ours /
llama.cpp, same file), MLX normalized (each engine's % of its own floor), MLX absolute (ours / MLX tok/s); the tier our
default reaches (4K 82/78/75, 32K 47.5/45.3/43.4) and its distance to the next in us/token.

usage: summarize.py OUT/campaign
"""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

SLOW, REF_SLOW, D8_LIMIT = 1.08, 1.05, 1.15
BW = 498.7e9
BYTES = {('q4km', 4096): 5.163e9, ('q4km', 32768): 8.921e9, ('mlx', 4096): 4.767e9, ('mlx', 32768): 8.525e9}
TIERS = {4096: (82.0, 78.0, 75.0), 32768: (47.5, 45.3, 43.4)}
ENGINES = ('llama', 'mlx', 'ei', 'ei-fx')
LABEL = {'llama': 'llama.cpp b12977', 'mlx': 'MLX 0.32.5', 'ei': 'EI default', 'ei-fx': 'EI fast-exact'}
SAMPLING = {'mlx': 'not exposed', 'ei': 'inside each GPU step (device sampler; not exposed)', 'ei-fx': 'inside each GPU step (not exposed)'}


def die_missing(p):
    print(f'MISSING INPUT: {p}', file=sys.stderr)
    sys.exit(2)


def need(p):
    if not Path(p).is_file():
        die_missing(p)
    return Path(p)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def med(xs):
    xs = [x for x in xs if num(x)]
    return st.median(xs) if xs else None


def p95(xs):
    xs = sorted(x for x in xs if num(x))
    return xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)] if xs else None


def f(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d), min(1.0, (c + r) / d)


def rate(k, n):
    if n == 0:
        return '—'
    lo, hi = wilson(k, n)
    return f'{k}/{n} = {k / n:.0%} ({lo:.0%}–{hi:.0%})'


def fast_level(vals):
    v = sorted(x for x in vals if num(x))
    if not v:
        return None
    return st.median(v[:max(1, min(len(v), max(3, len(v) // 4)))])


EARLY = 16   # decode steps 1-16 against 17-127 (Larry, 18:35)


def series(out, r):
    """Our run's per-step series from request.json: (GPU ms per step [128], wall gap ms [127]); None if unreadable."""
    try:
        q = json.loads((out / r['dir'] / 'request.json').read_text())
    except (OSError, ValueError, KeyError):
        return None
    return q.get('step_gpu_ms'), q.get('inter_token_ms')


def series_ok(gpu, gaps, ngen):
    return (isinstance(gpu, list) and isinstance(gaps, list) and len(gpu) == ngen and len(gaps) == ngen - 1
            and all(num(x) and x > 0 for x in gpu) and all(num(x) and x > 0 for x in gaps))


def split(gpu, gaps):
    """Early (decode steps 1-16) and late (17-127) medians and ratios, GPU and wall. gpu[k] is decode step k (k >= 1);
    gaps[k - 1] is decode step k's wall time (token k - 1 to token k)."""
    ge, gl = st.median(gpu[1:EARLY + 1]), st.median(gpu[EARLY + 1:])
    we, wl = st.median(gaps[:EARLY]), st.median(gaps[EARLY:])
    return dict(gpu_early=ge, gpu_late=gl, gpu_ratio=ge / gl, wall_early=we, wall_late=wl, wall_ratio=we / wl, step0_gpu=gpu[0])


def jsonl(p):
    rows = []
    for line in open(need(p)):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append(dict(error='unparsed line'))
    return rows


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    plan = json.loads(need(out / 'plan.json').read_text())
    if plan.get('smoke') or plan.get('reference_only'):
        print('SMOKE / reference-only campaign: never summarized as results (see smoke.md)', file=sys.stderr)
        sys.exit(3)
    env = json.loads(need(out / 'environment.json').read_text())
    runs = jsonl(out / 'runs.jsonl')
    dc_exit = need(out / 'display-check.exit').read_text().strip()
    display = {}
    for line in need(out / 'display-check.md').read_text().splitlines():
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) == 8 and c[0].isdigit():
            display[int(c[0])] = c[7]
    depth, ngen = plan['depth'], plan['ngen']
    aborted = [r for r in runs if r.get('kind') == 'abort']
    refs = {r['engine']: r for r in runs if r.get('kind') == 'reference'}
    timed = [r for r in runs if r.get('kind') == 'run']

    # ------------------------------------------------------------------------------------------------ validity
    covs = {}
    for r in timed:
        d = out / r['dir']
        claims = r.get('exit') == 0 and not r.get('failed')
        cf = d / 'covariates.jsonl'
        if not cf.is_file():
            if claims:
                die_missing(cf)   # a run that claims success without its covariates is a hard error
            covs[r['n']] = None
            continue
        rows = [x for x in jsonl(cf)]
        covs[r['n']] = rows[0] if rows else None

    def invalid(r):
        why = []
        if r.get('exit') != 0:
            why.append(f'exit {r.get("exit")}')
        if r.get('failed'):
            why.append(str(r['failed'])[:160])
        if r.get('parse_error') and r.get('parse_error') != r.get('failed'):
            why.append('parse error: ' + str(r['parse_error'])[:120])
        if r.get('ci_during_run') is not False:
            why.append(f'CI during run: {r.get("ci_during_run")}')
        if env.get('cpu_idle_check') and not str(r.get('cpu_idle') or '').startswith('CPU IDLE: '):
            why.append(f'no CPU-idle pass before the process: {r.get("cpu_idle")}'[:160])
        if r.get('sleep_events') is None or r.get('sleep_events'):
            why.append(f'sleep/wake events: {r.get("sleep_events")}'[:100])
        if r.get('power_ok') is not True:
            why.append(f'power_ok {r.get("power_ok")}')
        cv = covs.get(r['n'])
        if not cv:
            why.append('no covariate snapshot')
        else:
            if cv.get('errors'):
                why.append('covariate errors: ' + '; '.join(cv['errors'])[:120])
            if cv.get('ci_workers') != 0:
                why.append(f'CI workers {cv.get("ci_workers")}')
            if cv.get('powermode') != 2 or cv.get('ac') is not True:
                why.append(f'power mode {cv.get("powermode")}, AC {cv.get("ac")}')
        if r.get('telemetry') and not (out / r['dir'] / 'macmon.jsonl').is_file():
            why.append('macmon planned, no macmon.jsonl')
        if display.get(r['n']) != 'off':
            why.append(f'display check: {display.get(r["n"], "not in display-check.md")}')
        if r.get('prompt_tokens') != depth:
            why.append(f'prompt count {r.get("prompt_tokens")} (expected {depth})')
        if r.get('gen_tokens') != ngen:
            why.append(f'{r.get("gen_tokens")} generated tokens (expected {ngen})')
        if r['engine'] in ('ei', 'ei-fx') and r.get('tokens_equal_reference') is not True:
            why.append('tokens not shown equal to the reference')
        if r['engine'] in ('ei', 'ei-fx') and r.get('routes_as_expected') is not True:
            why.append('routes not as expected: ' + ('; '.join(r.get('route_diffs') or []) or 'not recorded')[:160])
        if r['engine'] in ('ei', 'ei-fx'):
            sr = series(out, r)
            if sr is None:
                why.append('per-step series missing (no readable request.json)')
            elif not series_ok(sr[0], sr[1], ngen):
                why.append(f'per-step series short or unparsed: {len(sr[0] or [])} GPU steps, {len(sr[1] or [])} wall gaps '
                           f'(expected {ngen} and {ngen - 1})')
            else:
                r['split'] = split(sr[0], sr[1])
        if not all(num(r.get(k)) and r.get(k) > 0 for k in ('decode_tok_s', 'step_ms', 'prompt_tok_s', 'request_ms')):
            why.append('a figure is missing')
        return why

    valid, excluded = [], []
    for r in timed:
        why = invalid(r)
        (excluded if why else valid).append(r)
        r['why'] = why
    by = {e: [r for r in valid if r['engine'] == e] for e in ENGINES}
    planned = {e: sum(1 for p in plan['processes'] if p['kind'] == 'run' and p['engine'] == e) for e in ENGINES}

    # ------------------------------------------------------------------------------------------------ classification
    lv, lv_wall = {}, {}
    for e in ENGINES:
        lv[e] = fast_level(r['step_ms'] for r in by[e])
        for r in by[e]:
            r['ratio'] = r['step_ms'] / lv[e]
            r['slow'] = r['ratio'] > SLOW
        if e in ('ei', 'ei-fx'):
            lv_wall[e] = fast_level(r.get('wall_step_ms') for r in by[e])
            for r in by[e]:
                r['ref_ratio'] = r['step_ms'] / r['ref_step_ms'] if num(r.get('ref_step_ms')) and r['ref_step_ms'] > 0 else None
                r['slow_ref'] = r['ref_ratio'] is not None and r['ref_ratio'] > REF_SLOW
                r['wall_ratio'] = r['wall_step_ms'] / lv_wall[e] if lv_wall[e] and num(r.get('wall_step_ms')) else None
                r['slow_wall'] = r['wall_ratio'] is not None and r['wall_ratio'] > SLOW

    L = [f'# Phase 3 qualification, {depth} tokens ({out.parent.name})', '',
         f'Seed {plan["seed"]}; N {plan["n"]} per engine; {len(timed)} timed processes recorded of '
         f'{sum(planned.values())} planned; arm `{Path(env["arm"]["dir"]).name}` (engine {env["arm"]["engine_commit"][:9]}, jar '
         f'{env["arm"]["engine_jar_sha256"][:12]}, shader manifest {env["arm"]["shader_manifest"][:12]}); EI JVM flags: '
         f'{" ".join(env.get("ei_flags") or []) or "none"}; EI end of generation: {env.get("ei_eog")}.',
         f'Gate precondition: bits-gate record {"PASS, " + str(env["gate"].get("identical")) + " of " + str(env["gate"].get("files")) + " identical" if env.get("gate", {}).get("verdict") == "PASS" else "MISSING"}. '
         f'Prompt: {depth} ids (BOS first, raw, no template), verified against llama.cpp\'s tokenizer; {ngen} tokens, greedy, EOS ignored.', '']
    if aborted:
        L += ['**ABORTED:** ' + aborted[0].get('reason', ''), '']
    # references
    L += ['## References (untimed; ours must reproduce them)', '', '| arm | exit | tokens | prompt count | tokens sha256 | failed |',
          '|---|---:|---:|---:|---|---|']
    for e in ('ei', 'ei-fx'):
        r = refs.get(e, {})
        L.append(f'| {LABEL[e]} | {r.get("exit")} | {r.get("gen_tokens")} | {r.get("prompt_tokens")} | {str(r.get("tokens_sha256"))[:16]} | '
                 f'{str(r.get("failed") or "")[:100]} |')
    L.append('')

    # routes (Larry, 23:22): every process of ours against expected-routes.json
    L += ['## Routes (expected-routes.json)', '',
          f'Every process of ours records its route state (read by reflection after the request: no GPU work); expected-routes.json '
          f'{str((env.get("expected_routes") or {}).get("sha256"))[:12]}. Only the untimed references also record the dispatch labels '
          'per step of one profiled 32-step cycle. A difference fails the run.', '',
          '| arm | timed runs with routes as expected / total | reference: state | reference: labels per step |', '|---|---:|---|---|']
    for e in ('ei', 'ei-fx'):
        t, rf = [r for r in timed if r['engine'] == e], refs.get(e, {})
        L.append(f'| {LABEL[e]} | {sum(r.get("routes_as_expected") is True for r in t)} / {len(t)} | '
                 f'{"as expected" if rf.get("routes_as_expected") is True else "NOT as expected"} | '
                 f'{"as expected" if rf.get("route_labels_as_expected") is True else "NOT as expected"} |')
    rdiff = []
    for r in [refs[e] for e in ('ei', 'ei-fx') if e in refs] + [r for r in timed if r['engine'] in ('ei', 'ei-fx')]:
        ok = r.get('routes_as_expected') is True and (r.get('kind') != 'reference' or r.get('route_labels_as_expected') is True)
        if not ok:
            dd = (r.get('route_diffs') or []) + (r.get('route_label_diffs') or [])
            rdiff.append(f'- process {r["n"]} ({LABEL[r["engine"]]}, {r.get("kind")}): ' + ('; '.join(dd) if dd else 'routes not recorded'))
    L += [''] + (rdiff or ['Differences: none.']) + ['']

    # prompt counts across engines
    counts = {e: sorted({r.get('prompt_tokens') for r in timed if r['engine'] == e and r.get('prompt_tokens') is not None}) for e in ENGINES}
    match = all(c == [depth] for c in counts.values() if c) and any(counts.values())
    L += ['## Prompt token counts (engine-reported, every timed run)', '',
          ', '.join(f'{LABEL[e]}: {counts[e] or "none"}' for e in ENGINES) + f'. All equal to {depth}: **{"yes" if match else "NO"}**.', '']

    # ------------------------------------------------------------------------------------------------ headline
    L += ['## Per engine (valid runs; each engine\'s own figure)', '',
          f'Display check exit {dc_exit}. Decode = straight after the prefill. p95 = the 95th percentile across runs of the '
          'per-token decode time (1000 / the run\'s decode rate); pooled = over every token gap of every valid run (engines that '
          'expose per-token times).', '',
          '| engine | valid / planned | decode tok/s median (min–max) | decode ms/token p95 (runs) | pooled gap p95 ms | prompt tok/s median | '
          'TTFT / prompt ms median | complete request ms median (p95) | sampling |', '|---|---:|---|---:|---:|---:|---:|---|---|']
    head = {}
    for e in ENGINES:
        v = by[e]
        rates = [r['decode_tok_s'] for r in v]
        head[e] = med(rates)
        gaps = []
        for r in v:
            if e == 'mlx':
                try:
                    gaps += json.loads((out / r['dir'] / 'result.json').read_text()).get('gaps_ms') or []
                except (OSError, ValueError):
                    pass
            elif e in ('ei', 'ei-fx'):
                try:
                    gaps += json.loads((out / r['dir'] / 'request.json').read_text()).get('inter_token_ms') or []
                except (OSError, ValueError):
                    pass
        samp = (f'{f(med(r.get("sampling_ms_per_token") for r in v), 4)} ms/token (median)' if e == 'llama' else SAMPLING[e])
        ttft = med(r.get('ttft_ms') if e != 'llama' else r.get('prompt_ms') for r in v)
        L.append(f'| {LABEL[e]} | {len(v)} / {planned[e]} | {f(head[e])} ({f(min(rates) if rates else None)}–{f(max(rates) if rates else None)}) | '
                 f'{f(p95(1000 / x for x in rates), 3)} | {f(p95(gaps), 3) if gaps else "—"} | {f(med(r["prompt_tok_s"] for r in v), 1)} | '
                 f'{f(ttft, 1)} | {f(med(r["request_ms"] for r in v), 1)} ({f(p95(r["request_ms"] for r in v), 1)}) | {samp} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ states
    L += ['## Slow classification (approved item 4: one rule for every engine)', '',
          f'Slow = per-step time > {SLOW} x the engine\'s fast level at {depth} (the median of its lowest quarter, at least 3 runs). '
          'Per-step time: llama.cpp eval ms/run; MLX median token gap; ours median GPU ms per decode step.', '',
          '| engine | fast level ms | slow rate (Wilson 95%) | fast: decode tok/s median (runs) | slow: decode tok/s median (runs) | '
          'fast: per-step ms | slow: per-step ms |', '|---|---:|---|---|---|---:|---:|']
    for e in ENGINES:
        v = by[e]
        fa, sl = [r for r in v if not r['slow']], [r for r in v if r['slow']]
        L.append(f'| {LABEL[e]} | {f(lv[e], 3)} | {rate(len(sl), len(v))} | {f(med(r["decode_tok_s"] for r in fa))} ({len(fa)}) | '
                 f'{f(med(r["decode_tok_s"] for r in sl))} ({len(sl)}) | {f(med(r["step_ms"] for r in fa), 3)} | {f(med(r["step_ms"] for r in sl), 3)} |')
    L += ['', 'Ours, the other rules alongside:', '',
          '| arm | REF rule (> 1.05 x the process\'s REF) | wall-gap rule (> 1.08 x fast wall level) | GPU rule agrees with REF | '
          'GPU rule agrees with wall | REF level / fast level |', '|---|---|---|---:|---:|---:|']
    for e in ('ei', 'ei-fx'):
        v = by[e]
        withref = [r for r in v if r.get('ref_ratio') is not None]
        L.append(f'| {LABEL[e]} | {rate(sum(r["slow_ref"] for r in withref), len(withref))} | {rate(sum(r["slow_wall"] for r in v), len(v))} | '
                 f'{sum(r["slow"] == r["slow_ref"] for r in withref)}/{len(withref)} | {sum(r["slow"] == r["slow_wall"] for r in v)}/{len(v)} | '
                 f'{f(med(r["ref_step_ms"] / lv[e] for r in withref) if lv[e] else None, 3)} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ D8
    d, fx = head.get('ei'), head.get('ei-fx')
    L += ['## D8: fast exact against default on decode', '']
    if d and fx:
        ratio = (1000 / fx) / (1000 / d)
        g = med(r['step_ms'] for r in by['ei-fx']), med(r['step_ms'] for r in by['ei'])
        L += [f'Per-token decode time, fast exact / default: **{ratio:.3f}** (median {f(fx)} against {f(d)} tok/s); limit {D8_LIMIT}: '
              f'**{"PASS" if ratio <= D8_LIMIT else "FAIL"}**. GPU ms per step: {f(g[0], 3)} against {f(g[1], 3)} '
              f'(x{(g[0] / g[1]) if all(g) else float("nan"):.3f}).', '']
    else:
        L += ['Not computable: an arm has no valid run.', '']

    # ------------------------------------------------------------------------------------------------ parity
    L += ['## The three parity claims (section 17)', '']
    if depth in TIERS and head.get('ei') and head.get('llama') and head.get('mlx'):
        fq, fm = BW / BYTES[('q4km', depth)], BW / BYTES[('mlx', depth)]
        ours, llama, mlx = head['ei'], head['llama'], head['mlx']
        L += [f'Floors at the mean decode position: Q4_K_M {fq:.1f} tok/s ({BYTES[("q4km", depth)] / 1e9:.3f} GB/token), MLX 4-bit '
              f'{fm:.1f} tok/s ({BYTES[("mlx", depth)] / 1e9:.3f} GB/token), at 498.7 GB/s.', '',
              '| engine | decode tok/s (median) | % of its floor |', '|---|---:|---:|']
        for e, fl in (('ei', fq), ('ei-fx', fq), ('llama', fq), ('mlx', fm)):
            if head.get(e):
                L.append(f'| {LABEL[e]} | {f(head[e])} | {head[e] / fl:.1%} |')
        L += ['', '| claim | measure | value | holds |', '|---|---|---:|---|',
              f'| llama.cpp parity | ours / llama.cpp (same GGUF) | {ours / llama:.3f} | {"yes" if ours >= llama else "no"} |',
              f'| MLX normalized | ours % of floor − MLX % of floor | {(ours / fq - mlx / fm) * 100:+.1f} pts | {"yes" if ours / fq >= mlx / fm else "no"} |',
              f'| MLX absolute | ours / MLX | {ours / mlx:.3f} | {"yes" if ours >= mlx else "no"} |', '']
        tiers = TIERS[depth]
        reached = next((i + 1 for i, t in enumerate(tiers) if ours >= t), None)
        nxt = tiers[reached - 2] if reached and reached > 1 else (tiers[-1] if not reached else None)
        gap_us = (1e6 / ours - 1e6 / nxt) if nxt else None
        L += [f'Tier (section 15): ours {f(ours)} tok/s reaches **{"tier " + str(reached) + " (" + str(tiers[reached - 1]) + ")" if reached else "no tier"}**'
              + (f'; the next ({nxt}) is {gap_us:.0f} us/token away' + (' (within ~20 us: the sampler rewrite is the first named follow-up)' if gap_us <= 20 else '')
                 if nxt else '; the top tier.'), '']
    else:
        L += ['Not computable: an engine has no valid run.', '']

    # ------------------------------------------------------------------------------------------------ covariates
    L += ['## Ours per step: decode steps 1–16 against 17–127 (supplementary, Larry 18:35)', '',
          'The tier is judged on the registered metric only (the decode rate and GPU ms per step over all 127 decode steps). '
          'Step 0 is the prompt\'s last pass (it draws the first token); decode steps 1–127 draw tokens 1–127. Per run: the median '
          'of steps 1–16 and of 17–127 and their ratio; per arm: the median of those across valid runs, the ratio\'s range. '
          'Every step: `ei-steps.csv`.', '',
          '| arm | runs | GPU ms 1–16 | GPU ms 17–127 | GPU ratio median (min–max) | wall ms 1–16 | wall ms 17–127 | '
          'wall ratio median (min–max) | registered GPU ms (127 steps) | step 0 GPU ms |', '|---|---:|---:|---:|---|---:|---:|---|---:|---:|']
    for e in ('ei', 'ei-fx'):
        v = [r for r in by[e] if r.get('split')]
        sp = [r['split'] for r in v]
        gr, wr = [x['gpu_ratio'] for x in sp], [x['wall_ratio'] for x in sp]
        L.append(f'| {LABEL[e]} | {len(v)} | {f(med(x["gpu_early"] for x in sp), 3)} | {f(med(x["gpu_late"] for x in sp), 3)} | '
                 f'{f(med(gr), 3)} ({f(min(gr) if gr else None, 3)}–{f(max(gr) if gr else None, 3)}) | {f(med(x["wall_early"] for x in sp), 3)} | '
                 f'{f(med(x["wall_late"] for x in sp), 3)} | {f(med(wr), 3)} ({f(min(wr) if wr else None, 3)}–{f(max(wr) if wr else None, 3)}) | '
                 f'{f(med(r["step_ms"] for r in v), 3)} | {f(med(x["step0_gpu"] for x in sp), 3)} |')
    msp = []
    for r in by['mlx']:
        try:
            g = json.loads((out / r['dir'] / 'result.json').read_text()).get('gaps_ms') or []
        except (OSError, ValueError):
            g = []
        if len(g) == ngen - 1 and all(num(x) and x > 0 for x in g):
            msp.append((st.median(g[:EARLY]), st.median(g[EARLY:])))
    if msp:
        mr = [a / b for a, b in msp]
        L.append(f'| {LABEL["mlx"]} (wall gaps only, for comparison) | {len(msp)} | — | — | — | {f(med(a for a, _ in msp), 3)} | '
                 f'{f(med(b for _, b in msp), 3)} | {f(med(mr), 3)} ({f(min(mr), 3)}–{f(max(mr), 3)}) | — | — |')
    L.append('')
    with open(out / 'ei-steps.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'round', 'engine', 'valid', 'step', 'tokens_drawn', 'gpu_ms', 'wall_ms'])
        for r in timed:
            if r['engine'] not in ('ei', 'ei-fx'):
                continue
            sr = series(out, r)
            if not sr or not isinstance(sr[0], list):
                continue
            gaps = sr[1] if isinstance(sr[1], list) else []
            for k, g in enumerate(sr[0]):
                w.writerow([r['n'], r.get('round'), r['engine'], not r['why'], k, k, g,
                            '' if k == 0 or k - 1 >= len(gaps) else gaps[k - 1]])

    L += ['## Slow rate by telemetry and thermal flag', '', 'Thermal flag = NSProcessInfo thermal state above nominal, a pmset thermal or '
          'performance warning, or a CPU speed/scheduler limit below 100 (the snapshot before the process).', '',
          '| engine | macmon on | macmon off | thermal flag set | clear |', '|---|---|---|---|---|']
    for e in ENGINES:
        v = by[e]
        for r in v:
            cv = covs.get(r['n']) or {}
            r['thermal'] = bool(cv.get('thermal_state')) or bool(cv.get('thermal_warning')) or bool(cv.get('performance_warning')) or any(
                x < 100 for k, x in (cv.get('therm_limits') or {}).items() if k != 'CPU_Available_CPUs')
        on, off = [r for r in v if r.get('telemetry')], [r for r in v if not r.get('telemetry')]
        th, cl = [r for r in v if r['thermal']], [r for r in v if not r['thermal']]
        L.append(f'| {LABEL[e]} | {rate(sum(r["slow"] for r in on), len(on))} | {rate(sum(r["slow"] for r in off), len(off))} | '
                 f'{rate(sum(r["slow"] for r in th), len(th))} | {rate(sum(r["slow"] for r in cl), len(cl))} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ excluded, inventory
    L += ['## Excluded runs (each with its reasons)', '']
    L += [f'- process {r["n"]} ({LABEL[r["engine"]]}, round {r.get("round")}): ' + '; '.join(r['why']) for r in excluded] or ['- none.']
    L += ['', '## Inventory', '', '| n | round | engine | start | s | exit | prompt | gen | decode tok/s | per-step ms | ratio | state | REF ratio | '
          'macmon | valid |', '|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|']
    for r in timed:
        L.append(f'| {r["n"]} | {r.get("round")} | {r["engine"]} | {str(r.get("started", ""))[11:19]} | {r.get("seconds", "")} | {r.get("exit")} | '
                 f'{r.get("prompt_tokens")} | {r.get("gen_tokens")} | {f(r.get("decode_tok_s"))} | {f(r.get("step_ms"), 3)} | '
                 f'{f(r.get("ratio"), 3)} | {"" if "slow" not in r else ("slow" if r["slow"] else "fast")} | {f(r.get("ref_ratio"), 3)} | '
                 f'{"on" if r.get("telemetry") else "off"} | {"yes" if not r["why"] else "no"} |')
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    cols = ['n', 'round', 'engine', 'started', 'seconds', 'exit', 'prompt_tokens', 'gen_tokens', 'decode_tok_s', 'step_ms', 'wall_step_ms',
            'ref_step_ms', 'prompt_tok_s', 'ttft_ms', 'request_ms', 'sampling_ms_per_token', 'ratio', 'slow', 'ref_ratio', 'slow_ref',
            'telemetry', 'gpu_early', 'gpu_late', 'gpu_ratio', 'wall_early', 'wall_late', 'wall_ratio', 'valid', 'why',
            'routes_as_expected', 'route_diffs', 'routes']
    with open(out / 'runs.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in timed:
            w.writerow([('; '.join(r['why']) if k == 'why' else (not r['why']) if k == 'valid' else
                         json.dumps(r.get(k), sort_keys=True) if k in ('route_diffs', 'routes') else
                         (r.get('split') or {}).get(k) if k.startswith(('gpu_', 'wall_')) and k not in ('wall_step_ms',) else r.get(k)) for k in cols])
    print('\n'.join(L))


if __name__ == '__main__':
    main()
