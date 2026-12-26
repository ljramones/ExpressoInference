"""Phase 3 slow-state probe summary (the maintainer, 2026-12-14 09:55, 10:00, 10:30, 10:40). Reads one window's OUT
directory (campaign.py: plan.json, runs.jsonl, one directory per process) and writes OUT/summary.md (also printed) and
OUT/states.csv (one row per classified request).

Classification, per request (every request at a depth decodes the same 127 positions after the same prompt):
  ours   primary: the request's GPU ms per decode step (median of its first 127 decode steps; command-buffer GPU time)
         over the depth's fast level (the median of the lowest quarter of that depth's requests): slow if > 1.08, between
         the known levels (fast x1.00, slow x1.15-1.21). Beside it, state-check.py's rule: over the process's REF
         (BenchRun's generate() cycle after a whole untimed cycle; REF runs first, mid-process and last, interpolated in
         time; a REF > 5% above the process's lowest is set aside): slow if > 1.05. The REF rule fails when REF runs off
         the fast level (the 2026-12-14 smoke on a hot GPU: REF 11-20% above every request), hence the primary rule.
  llama  llama-bench tg tok/s per process: slow if more than 5% below the median of the runs.
  mlx    the median gap between tokens (first 127) per process: slow if more than 5% above the median of the runs.
Key comparison (10:40): CTRL.p (BenchRun's order: profiled decode() and generate() cycles, then the request) against
CTRL.u (the same cycles unprofiled, in processes with no profiled cycle anywhere): slow rates with Wilson 95% intervals
and Fisher's exact test; the same for every other cell against CTRL.p.
A missing input file is a hard error: exit 2 with "MISSING INPUT: path".

usage: summarize.py OUT
"""
import csv
import importlib.util
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOW = 1.05
CLUSTER_SLOW = 1.08
REF_OUTLIER = 1.05
OTHER_SLOW = 0.05


def die_missing(p):
    print(f'MISSING INPUT: {p}', file=sys.stderr)
    sys.exit(2)


def need(p):
    if not Path(p).is_file():
        die_missing(p)
    return Path(p)


def med(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return st.median(xs) if xs else None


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


def fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]] (a/b: slow/fast of one group, c/d of the other)."""
    n1, n2, k, n = a + b, c + d, a + c, a + b + c + d
    if n1 == 0 or n2 == 0:
        return None

    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = pmf(a)
    return min(1.0, sum(pmf(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pmf(x) <= p0 * (1 + 1e-9)))


def rate(v):
    k = sum(c['slow'] for c in v)
    lo, hi = wilson(k, len(v))
    return k, f'{k}/{len(v)} = {k / len(v):.0%} ({lo:.0%}–{hi:.0%})' if v else '—'


def read_csv(p):
    with open(need(p)) as fh:
        return list(csv.DictReader(fh))


def fl(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return None


def jsonl(p):
    rows = []
    for line in open(need(p)):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def window(samples, t0, t1, key):
    """Median of macmon's key over samples taken inside [t0, t1] (a sample covers the 100 ms before its receipt)."""
    if t0 is None or t1 is None:
        return None
    return med([s.get(key) for s in samples if s.get(key) is not None and t0 <= s['recv_ms'] - 50 <= t1])


OWN = ('java', 'top', 'macmon', 'python', 'Python', 'kernel_task', 'powermetrics', 'llama-bench', 'caffeinate')


def other_cpu(top):
    """CPU % of the top processes that aren't the probe's own (java, top, macmon, Python, ...) or the kernel."""
    total = 0.0
    for row in top:
        f = row.split()
        if len(f) >= 4 and not any(f[3].startswith(o) for o in OWN):
            try:
                total += float(f[1])
            except ValueError:
                pass
    return total


def base_spec(spec):
    return '.'.join(x for x in spec.split('.') if x not in ('t', 'v'))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    plan = json.loads(need(out / 'plan.json').read_text())
    runs = [json.loads(l) for l in open(need(out / 'runs.jsonl')) if l.strip()]
    L = [f'# Slow-state probe summary ({out.name})', '',
         f'Plan seed {plan["seed"]}{" (smoke)" if plan.get("smoke") else ""}: {len(plan["processes"])} processes planned, {len(runs)} recorded; '
         f'estimated {plan.get("estimated_s", 0) / 60:.0f} min; powermetrics validation {"planned" if plan.get("powermetrics") else "not planned (no sudo)"}.', '']

    # ------------------------------------------------------------------------------------------------ validity
    # Guards fail closed (the maintainer, 12:55): a run counts only if every check passed and was read; an error, a missing
    # check or an unparsed result excludes it (listed under Failures). The display check (display-check.py, run by
    # state-probe.sh before this) must exist and clear the run.
    dc_exit = need(out / 'display-check.exit').read_text().strip()
    display = {}
    for line in need(out / 'display-check.md').read_text().splitlines():
        f_ = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(f_) == 8 and f_[0].isdigit():
            display[int(f_[0])] = f_[7]

    def invalid(r):
        why = []
        if r.get('exit') != 0:
            why.append(f'exit {r.get("exit")}')
        if r.get('failed'):
            why.append(str(r['failed'])[:80])
        if r.get('parse_error'):
            why.append('parse error: ' + str(r['parse_error'])[:80])
        if r.get('ci_during_run') is not False:
            why.append(f'CI during run: {r.get("ci_during_run")}')
        if r.get('sleep_events') is None or r.get('sleep_events'):
            why.append(f'sleep/wake events: {r.get("sleep_events")}'[:80])
        if r.get('power_ok') is not True:
            why.append(f'power_ok {r.get("power_ok")}')
        if r['engine'].startswith('ei') and r.get('probe_complete') is not True:
            why.append(f'probe_complete {r.get("probe_complete")}')
        if display.get(r['n']) != 'off':
            why.append(f'display check: {display.get(r["n"], "not in display-check.md")}')
        return why

    # ------------------------------------------------------------------------------------------------ inputs
    cells, steps, prof, kern, macmon, pm, covs = [], {}, [], [], {}, {}, {}
    llama, mlx, failed = [], [], []
    inv = ['## Inventory', '', '| n | process | depth | started | s | exit | requests | notes |', '|---:|---|---:|---|---:|---:|---:|---|']
    for r in runs:
        d = out / r['dir']
        notes = []
        for cond, note in ((r.get('failed'), (r.get('failed') or '')[:80]), (r.get('ci_during_run'), 'CI during run'),
                           (r.get('sleep_events'), f'{len(r.get("sleep_events") or [])} sleep/wake events'),
                           (r.get('power_ok') is False, 'not AC/High Power'), (r.get('telemetry'), 'macmon (process)')):
            if cond:
                notes.append(note)
        ncell = sum(1 for c in (r.get('cells') or []) if not c.startswith('REF'))
        inv.append(f'| {r["n"]} | {r["engine"]} | {r["depth"]} | {r.get("started", "")[5:16]} | {r.get("seconds", "")} | {r.get("exit")} | '
                   f'{ncell or ""} | {"; ".join(notes)} |')
        why = invalid(r)
        if why:
            r['why'] = why
            failed.append(r)
            continue
        if r['engine'].startswith('ei'):
            need(d / 'summary.json')
            pc = read_csv(d / 'cells.csv')
            for c in pc:
                c['proc'], c['engine'] = r['n'], r['engine']
                c['base'] = base_spec(c['spec'])
                cells.append(c)
            for s in read_csv(d / 'steps.csv'):
                steps.setdefault((r['n'], s['idx']), []).append(s)
            for p in read_csv(d / 'profile.csv'):
                p['proc'] = r['n']
                prof.append(p)
            for k in read_csv(d / 'kernels.csv'):
                k['proc'] = r['n']
                kern.append(k)
            for cv in jsonl(d / 'covariates.jsonl'):
                covs[(r['n'], str(cv.get('label')))] = cv
            if any(c['telemetry'] != 'off' for c in pc) or any('.t' in c or '.v' in c for c in r.get('cells') or []):
                macmon[r['n']] = [s for s in jsonl(d / 'macmon.jsonl') if 'recv_ms' in s and 'kind' not in s]
            if r.get('validation'):
                txt = need(d / 'powermetrics.txt').read_text()
                launch = float(need(d / 'powermetrics.start').read_text().split()[0])
                pm[r['n']] = (txt, launch, (d / 'powermetrics.err').read_text() if (d / 'powermetrics.err').is_file() else '')
        else:
            cv = jsonl(d / 'covariates.jsonl')
            r['cov'] = cv[0] if cv else {}
            why = (['no covariate snapshot'] if not cv else []) + list(r['cov'].get('errors') or [])
            if cv and r['cov'].get('ci_workers') != 0:
                why.append(f'CI workers {r["cov"].get("ci_workers")}')
            if why:   # fail closed, as for our requests
                r['why'] = why
                failed.append(r)
                continue
            if r.get('telemetry'):
                macmon[r['n']] = [s for s in jsonl(d / 'macmon.jsonl') if 'recv_ms' in s and 'kind' not in s]
            if r['engine'] == 'llama':
                need(d / 'stdout.log')
                llama.append(r)
            else:
                res = json.loads(need(d / 'result.json').read_text())
                res['run'] = r
                mlx.append(res)
    L += inv + ['']
    L += ['## Failures (excluded from everything below)', '',
          f'Display check (display-check.py) exit {dc_exit}' + (' (every measured run off).' if dc_exit == '0' else ': some run had the display on or unknown.'), '']
    if failed:
        L += [f'- process {r["n"]} ({r["engine"]}, {r["depth"]}): ' + '; '.join(r['why']) for r in failed]
    else:
        L.append('- no process excluded.')
    L.append('')

    # ------------------------------------------------------------------------------------------------ classify ours
    refs, dropped = {}, {}
    for c in cells:
        if c['arm'] == 'REF':
            refs.setdefault(c['proc'], []).append((fl(c, 'cell_start_ms'), fl(c, 'ref_gpu_p50_ms')))
    for pn, rs in refs.items():
        lo = min(v for _, v in rs)
        dropped[pn] = [x for x in rs if x[1] > lo * REF_OUTLIER]
        refs[pn] = sorted(x for x in rs if x[1] <= lo * REF_OUTLIER)
    req = []
    for c in cells:
        if c['arm'] == 'REF' or fl(c, 'gpu_p50_127_ms') is None:
            continue
        c['ref_rule'] = None
        if c['proc'] in refs:   # state-check.py's rule: against the process's REF, interpolated in time
            rs, t = refs[c['proc']], fl(c, 'cell_start_ms')
            before = [x for x in rs if x[0] <= t]
            after = [x for x in rs if x[0] > t]
            if before and after:
                (t0, v0), (t1, v1) = before[-1], after[0]
                ref = v0 + (v1 - v0) * (t - t0) / (t1 - t0)
            else:
                ref = (before[-1] if before else after[0])[1]
            c['ref'] = ref
            c['ref_rule'] = fl(c, 'gpu_p50_127_ms') / ref
        c['tele_on'] = c['telemetry'] != 'off'
        req.append(c)
    # Primary rule: against the depth's fast cluster (every request at a depth decodes the same 127 positions): the fast
    # level is the median of the lowest quarter of that depth's requests; slow if > CLUSTER_SLOW, between the known
    # levels (fast x1.00, slow x1.15-1.21). The REF rule fails when REF itself runs off the fast level (the 2026-12-14
    # smoke on a hot GPU: REF 11-20% above every request).
    bad_req = []
    for c in req:
        cv = covs.get((c['proc'], c['idx']), {})
        why = ([] if cv else ['no covariate snapshot']) + list(cv.get('errors') or [])
        if cv and cv.get('ci_workers') != 0:
            why.append(f'CI workers {cv.get("ci_workers")}')
        if cv and (cv.get('powermode') != 2 or cv.get('ac') is not True):
            why.append(f'power mode {cv.get("powermode")}, AC {cv.get("ac")}')
        if why:
            c['why'] = why
            bad_req.append(c)
    req = [c for c in req if 'why' not in c]
    fast_level = {}
    for dep in {int(c['depth']) for c in req}:
        v = sorted(fl(c, 'gpu_p50_127_ms') for c in req if int(c['depth']) == dep)
        fast_level[dep] = st.median(v[:max(1, min(len(v), max(3, len(v) // 4)))])
    for c in req:
        cv = covs.get((c['proc'], c['idx']), {})
        c['cov'] = cv
        c['load1'] = float(cv['load'].split()[0]) if cv.get('load') else None
        c['ci'] = cv.get('ci_workers')
        c['thermal_flag'] = bool(cv) and (bool(cv.get('thermal_state')) or cv.get('thermal_warning') or cv.get('performance_warning') or
                                          any(v < 100 for k, v in (cv.get('therm_limits') or {}).items() if k != 'CPU_Available_CPUs') or
                                          cv.get('powermode') != 2 or not cv.get('ac'))
        c['other_cpu'] = other_cpu(cv.get('top') or []) if cv else None
        c['hour'] = cv.get('local', '')[11:16]
        c['ratio'] = fl(c, 'gpu_p50_127_ms') / fast_level[int(c['depth'])]
        c['slow'] = c['ratio'] > CLUSTER_SLOW
        c['slow_ref'] = c['ref_rule'] is not None and c['ref_rule'] > SLOW
        c.setdefault('ref', None)
    with open(out / 'states.csv', 'w') as fh:
        w = csv.writer(fh)
        cols = ['engine', 'proc', 'idx', 'depth', 'base', 'spec', 'arm', 'prefix', 'telemetry', 'request_index', 'prior_generate_calls',
                'prior_decode_steps', 'prior_profiled_cycles', 'before', 'gpu_p50_127_ms', 'ratio', 'state', 'ref', 'ref_rule', 'state_ref_rule',
                'request_ms', 'prefill_ms', 'prefix_decode_gpu_p50_ms', 'prefix_generate_gpu_p50_ms', 'hash_128', 't1_check', 'same_as_reference',
                'hour', 'load1', 'ci', 'thermal_flag', 'other_cpu']
        w.writerow(cols)
        for c in req:
            row = []
            for k in cols:
                if k == 'state':
                    row.append('slow' if c['slow'] else 'fast')
                elif k == 'state_ref_rule':
                    row.append('' if c['ref_rule'] is None else ('slow' if c['slow_ref'] else 'fast'))
                elif k in ('ref', 'ratio', 'ref_rule'):
                    row.append('' if c.get(k) is None else f'{c[k]:.4f}')
                else:
                    row.append(c.get(k))
            w.writerow(row)
    L += ['## Requests excluded (covariate snapshot missing or in error, CI workers not 0, or not AC + High Power)', '']
    L += [f'- process {c["proc"]} cell {c["idx"]} ({c["spec"]}): ' + '; '.join(c['why'])[:200] for c in bad_req] or ['- none.']
    L.append('')
    main_depth = 4096 if any(int(c['depth']) == 4096 for c in req) else max((int(c['depth']) for c in req), default=0)
    main = [c for c in req if int(c['depth']) == main_depth and c['engine'] in ('ei-p', 'ei-u')]

    # ------------------------------------------------------------------------------------------------ key comparison
    def group(spec):
        return [c for c in main if c['base'] == spec]
    kp, ku = group('CTRL.p'), group('CTRL.u')
    L += ['## Key comparison: does the profiled cycle before the request cause the slow state? (10:40)', '',
          f'CTRL.p = BenchRun\'s order (a profiled decode() cycle, then a profiled generate() cycle, then truncate(0) and the '
          f'{main_depth}-token request). CTRL.u = the same cycles unprofiled, in JVMs that never profile. Slow = the request\'s GPU ms '
          f'per step (median of 127) > {CLUSTER_SLOW} x the depth\'s fast level ({f(fast_level.get(main_depth), 3)} ms: the median of the '
          f'lowest quarter of its requests). state-check.py\'s REF rule (> {SLOW} x the process\'s REF) is shown beside it.', '']
    if kp or ku:
        a, b = sum(c['slow'] for c in kp), sum(c['slow'] for c in ku)
        p = fisher(a, len(kp) - a, b, len(ku) - b)
        L += ['| cell | requests | slow rate (Wilson 95%) | fast GPU ms (ratio) | slow GPU ms (ratio) |', '|---|---:|---|---|---|']
        for name, v in (('CTRL.p', kp), ('CTRL.u', ku)):
            fa, sl = [c for c in v if not c['slow']], [c for c in v if c['slow']]
            L.append(f'| {name} | {len(v)} | {rate(v)[1]} | {f(med(fl(c, "gpu_p50_127_ms") for c in fa))} ({f(med(c["ratio"] for c in fa), 3)}) | '
                     f'{f(med(fl(c, "gpu_p50_127_ms") for c in sl))} ({f(med(c["ratio"] for c in sl), 3)}) |')
        L += ['', f'Fisher\'s exact test, CTRL.p against CTRL.u (two-sided): p = {f(p, 4)}.' if p is not None else 'Fisher: one group is empty.']
        ra = [sum(c['slow_ref'] for c in v) for v in (kp, ku)]
        agree = sum(1 for c in kp + ku if c['ref_rule'] is not None and c['slow'] == c['slow_ref'])
        pr = fisher(ra[0], len(kp) - ra[0], ra[1], len(ku) - ra[1])
        L += ['', f'REF rule (state-check.py): CTRL.p {ra[0]}/{len(kp)}, CTRL.u {ra[1]}/{len(ku)}, Fisher p = {f(pr, 4)}; the two rules agree on '
                  f'{agree} of {sum(1 for c in kp + ku if c["ref_rule"] is not None)} requests. REF level against the fast level: median '
                  f'{f(med(c["ref"] / fast_level[int(c["depth"])] for c in kp + ku if c["ref"]), 3)}.']
        L += ['', 'By request index in the JVM (1 = the first request the JVM ran) and by telemetry:', '',
              '| cell | index 1 | index > 1 | macmon on | macmon off |', '|---|---|---|---|---|']
        for name, v in (('CTRL.p', kp), ('CTRL.u', ku)):
            L.append(f'| {name} | {rate([c for c in v if c["request_index"] == "1"])[1]} | {rate([c for c in v if c["request_index"] != "1"])[1]} | '
                     f'{rate([c for c in v if c["tele_on"]])[1]} | {rate([c for c in v if not c["tele_on"]])[1]} |')
        L += ['', 'The profiled cycles\' own GPU ms per step (prefix decode() and generate() cycles, median), by the state of the '
                  'request that followed:', '', '| cell | request state | requests | prefix decode() GPU ms | prefix generate() GPU ms |',
              '|---|---|---:|---:|---:|']
        for name, v in (('CTRL.p', kp), ('CTRL.u', ku)):
            for state in (False, True):
                x = [c for c in v if c['slow'] == state]
                if x:
                    L.append(f'| {name} | {"slow" if state else "fast"} | {len(x)} | {f(med(fl(c, "prefix_decode_gpu_p50_ms") for c in x), 3)} | '
                             f'{f(med(fl(c, "prefix_generate_gpu_p50_ms") for c in x), 3)} |')
        L += ['', 'Existing data (the lead, 10:40): the 12 slow and the 51 fast 4K BenchRun requests all followed the two profiled '
                  'cycles, and so did all 62 32K requests (0 slow). If profiling is the cause, its effect is probabilistic and does '
                  'not survive a ~67 s prefill; the K = 3 and K = 10 cells below test the long prefill at 4K.', '']

    # ------------------------------------------------------------------------------------------------ covariates
    if main:
        L += [f'## Slow rate against covariates (every request at {main_depth}; one snapshot per request at its cell\'s start)', '',
              'Thermal flag = NSProcessInfo.thermalState above nominal, a pmset thermal or performance warning, a CPU speed or scheduler '
              'limit below 100, power mode not High Power, or not on AC. Other CPU = the summed CPU % of the top-8 processes that are not '
              'the probe\'s own (java, top, macmon, Python, kernel_task, powermetrics). CI = active runner workers.', '',
              '| covariate | bin | requests | slow rate (95%) | CTRL.p | CTRL.u |', '|---|---|---:|---|---|---|']
        t0 = min(fl(c, 'cell_start_ms') for c in main)

        def bins(name, key, edges, fmt):
            for i in range(len(edges) - 1):
                v = [c for c in main if key(c) is not None and edges[i] <= key(c) < edges[i + 1]]
                if v:
                    L.append(f'| {name} | {fmt(edges[i], edges[i + 1])} | {len(v)} | {rate(v)[1]} | {rate([c for c in v if c["base"] == "CTRL.p"])[1]} | '
                             f'{rate([c for c in v if c["base"] == "CTRL.u"])[1]} |')
        bins('minutes into the window', lambda c: (fl(c, 'cell_start_ms') - t0) / 60000, [0, 15, 30, 45, 60, 75, 90, 1e9],
             lambda a, b: f'{a:.0f}–{b:.0f}' if b < 1e8 else f'{a:.0f}+')
        clocks = sorted({c['hour'] for c in main if c['hour']})
        if clocks:
            L.append(f'| (clock time) | {clocks[0]}–{clocks[-1]} | | | | |')
        bins('load average (1 min)', lambda c: c['load1'], [0, 3, 5, 8, 1e9], lambda a, b: f'{a:.0f}–{b:.0f}' if b < 1e8 else f'{a:.0f}+')
        bins('other CPU %', lambda c: c['other_cpu'], [0, 25, 75, 1e9], lambda a, b: f'{a:.0f}–{b:.0f}' if b < 1e8 else f'{a:.0f}+')
        bins('CI workers', lambda c: c['ci'], [0, 1, 1e9], lambda a, b: '0' if a == 0 else '1+')
        bins('thermal flag', lambda c: (1 if c['thermal_flag'] else 0) if c['cov'] else None, [0, 1, 2], lambda a, b: 'set' if a else 'clear')
        tg = [c for c in main if c['proc'] in macmon and c['tele_on']]
        for c in tg:
            c['gpu_temp'] = window(macmon[c['proc']], fl(c, 'prefill_end_ms'), fl(c, 'last_token_ms'), 'gpu_temp')
        bins('GPU °C in the decode (macmon cells)', lambda c: c.get('gpu_temp') if c in tg else None, [0, 70, 80, 90, 1e9],
             lambda a, b: f'{a:.0f}–{b:.0f}' if b < 1e8 else f'{a:.0f}+')
        missing = sum(1 for c in main if not c['cov'])
        if missing:
            L.append(f'\n{missing} request(s) without a covariate snapshot.')
        L.append('')

    # ------------------------------------------------------------------------------------------------ every cell
    L += [f'## Every cell at {main_depth}: slow rate with Wilson 95% interval, Fisher\'s exact against CTRL.p', '',
          'Request ms = from the start of the request (after the prefix cycles and any idle gap) to its last token, including '
          'any warm-up decode, idle, workload or disposable step of the arm. Tokens = the first 128 against the process\'s reference '
          '(its first non-split request; same context, model and seed).', '',
          '| cell | requests | slow rate (95%) | p vs CTRL.p | fast GPU ms (ratio) | slow GPU ms (ratio) | request ms (median) | '
          'intervention ms | tokens = reference | t1 check |', '|---|---:|---|---:|---|---|---:|---:|---:|---|']
    order = ['CTRL.p', 'CTRL.u', 'CTRL.p.g10000', 'CTRL.p.k3', 'CTRL.p.k10', 'CTRL.p.n1024', 'D.p', 'G.p', 'W.p', 'CAN.p', 'E.p', 'F.p']
    specs = sorted({c['base'] for c in main}, key=lambda s: (order.index(s) if s in order else 99, s))
    a0 = sum(c['slow'] for c in kp)
    for s in specs:
        v = group(s)
        k = sum(c['slow'] for c in v)
        p = fisher(k, len(v) - k, a0, len(kp) - a0) if s != 'CTRL.p' and kp else None
        fa, sl = [c for c in v if not c['slow']], [c for c in v if c['slow']]
        same = sum(1 for c in v if c['same_as_reference'] in ('same', 'reference'))
        t1 = [c['t1_check'] for c in v if c['t1_check'] not in ('-', 'ok')]
        iv = [fl(c, 'intervention_ms') for c in v if (fl(c, 'intervention_ms') or -1) >= 0]
        L.append(f'| {s} | {len(v)} | {rate(v)[1]} | {f(p, 3) if p is not None else ""} | '
                 f'{f(med(fl(c, "gpu_p50_127_ms") for c in fa))} ({f(med(c["ratio"] for c in fa), 3)}) | '
                 f'{f(med(fl(c, "gpu_p50_127_ms") for c in sl))} ({f(med(c["ratio"] for c in sl), 3)}) | {f(med(fl(c, "request_ms") for c in v), 0)} | '
                 f'{f(med(iv), 1) if iv else ""} | {same}/{len(v)} | {"ok" if not t1 else "; ".join(t1[:3])} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ ratio histogram
    if main:
        L += [f'## Ratio distribution at {main_depth} (request GPU ms / the depth\'s fast level)', '', '```', '            CTRL.p  CTRL.u  other']
        for i in range(17):
            lo = 0.94 + 0.02 * i
            row = [sum(1 for c in grp if c['ratio'] is not None and (lo <= c['ratio'] < lo + 0.02 if i < 16 else c['ratio'] >= lo))
                   for grp in (kp, ku, [c for c in main if c['base'] not in ('CTRL.p', 'CTRL.u')])]
            L.append(f'{lo:.2f}{"-" + format(lo + 0.02, ".2f") if i < 16 else "+    "}  {row[0]:6d}  {row[1]:6d}  {row[2]:5d}')
        L += ['```', '']

    # ------------------------------------------------------------------------------------------------ references
    L += ['## Fast-state references (REF, GPU ms per step) per process', '', '| process | kind | depth | REF in order | set aside (> 5% above the lowest) |',
          '|---:|---|---:|---|---|']
    for pn in sorted(set(c['proc'] for c in cells if c['arm'] == 'REF')):
        allr = sorted((fl(c, 'cell_start_ms'), fl(c, 'ref_gpu_p50_ms')) for c in cells if c['proc'] == pn and c['arm'] == 'REF')
        kind = next(c['engine'] for c in cells if c['proc'] == pn)
        dep = next(c['depth'] for c in cells if c['proc'] == pn)
        L.append(f'| {pn} | {kind} | {dep} | {", ".join(f"{v:.2f}" for _, v in allr)} | {", ".join(f"{v:.2f}" for _, v in dropped.get(pn, [])) or "—"} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ per state, per depth
    L += ['## Per state, every request of ours', '', '| depth | requests | slow | fast GPU ms (ratio) | slow GPU ms (ratio) | slow - fast |',
          '|---:|---:|---:|---|---|---:|']
    for dep in sorted({int(c['depth']) for c in req}):
        v = [c for c in req if int(c['depth']) == dep]
        fa, sl = [c for c in v if not c['slow']], [c for c in v if c['slow']]
        fg, sg = med(fl(c, 'gpu_p50_127_ms') for c in fa), med(fl(c, 'gpu_p50_127_ms') for c in sl)
        L.append(f'| {dep} | {len(v)} | {len(sl)} | {f(fg)} ({f(med(c["ratio"] for c in fa), 3)}) | {f(sg)} ({f(med(c["ratio"] for c in sl), 3)}) | '
                 f'{f(sg - fg) if fg and sg else "—"} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ per process
    if main:
        L += ['## Per process: is the state drawn per request or per process?', '',
              '| process | kind | requests | slow | sequence (s slow, . fast; | marks a REF) |', '|---:|---|---:|---:|---|']
        pairs = both = 0
        k_all = sum(c['slow'] for c in main)
        for pn in sorted({c['proc'] for c in main}):
            seq_cells = sorted((c for c in cells if c['proc'] == pn), key=lambda c: int(c['idx']))
            seq, prev = '', None
            for c in seq_cells:
                if c['arm'] == 'REF':
                    seq += '|'
                    continue
                cc = next((x for x in main if x['proc'] == pn and x['idx'] == c['idx']), None)
                if cc is None:
                    continue
                seq += 's' if cc['slow'] else '.'
                if prev is not None:
                    pairs += 1
                    both += prev and cc['slow']
                prev = cc['slow']
            v = [c for c in main if c['proc'] == pn]
            L.append(f'| {pn} | {v[0]["engine"]} | {len(v)} | {sum(c["slow"] for c in v)} | `{seq}` |')
        pr = k_all / len(main)
        L += ['', f'Adjacent slow pairs: {both} of {pairs}; {pairs * pr * pr:.1f} expected if each request drew its state independently '
                  f'at the overall rate ({pr:.0%}).', '']

    # ------------------------------------------------------------------------------------------------ prefill duration
    L += ['## Prefill duration as a variable (all after the two profiled cycles, BenchRun\'s order)', '',
          '| depth | cell | prefills before the decode | requests | slow rate (95%) | request\'s own prefill s | extra prefill s |',
          '|---:|---|---:|---:|---|---:|---:|']
    for dep in sorted({int(c['depth']) for c in req}):
        for s in ('CTRL.p', 'CTRL.p.k3', 'CTRL.p.k10'):
            v = [c for c in req if int(c['depth']) == dep and c['base'] == s]
            if v:
                L.append(f'| {dep} | {s} | {v[0]["k"]} | {len(v)} | {rate(v)[1]} | {f(med(fl(c, "prefill_ms") for c in v) / 1000, 1)} | '
                         f'{f(med(fl(c, "extra_prefill_ms") for c in v) / 1000, 1)} |')
    L.append('')

    # ------------------------------------------------------------------------------------------------ long requests
    longc = [c for c in req if int(c['n']) >= 512]
    if longc:
        L += ['## Long requests: transient or persistent?', '',
              'Per 128-step block: the block\'s median GPU ms over the same block\'s median across the fast-classed long requests '
              '(context grows over the request, so blocks are compared index by index). "ends" = the first block from which every '
              'block is below 1.05, with the time since the first decode step.', '']
        series = {}
        for c in longc:
            s = sorted(steps.get((c['proc'], c['idx']), []), key=lambda s: int(s['step']))
            series[(c['proc'], c['idx'])] = ([int(x['gpu_ns']) / 1e6 for x in s], [float(x['token_epoch_ms']) for x in s])
        fast = [series[(c['proc'], c['idx'])][0] for c in longc if not c['slow']]
        nb = max(len(v[0]) for v in series.values()) // 128
        base = [med(med(v[b * 128:(b + 1) * 128]) for v in fast if len(v) >= (b + 1) * 128) if fast else None for b in range(nb)]
        L += ['| process | idx | state (first 127) | ' + ' | '.join(f'b{b}' for b in range(nb)) + ' | ends |', '|---:|---:|---|' + '---:|' * nb + '---|']
        for c in longc:
            g, t = series[(c['proc'], c['idx'])]
            rat = [(med(g[b * 128:(b + 1) * 128]) / base[b]) if base[b] and len(g) >= (b + 1) * 128 else None for b in range(nb)]
            ends = '—'
            if c['slow']:
                ends = 'persists'
                for b in range(nb):
                    if all(x is not None and x < SLOW for x in rat[b:]):
                        ends = f'block {b} (~{(t[b * 128] - t[0]) / 1000:.1f} s after the first decode step)'
                        break
            L.append(f'| {c["proc"]} | {c["idx"]} | {"slow" if c["slow"] else "fast"} ({f(c["ratio"], 3)}) | ' + ' | '.join(f(x, 3) for x in rat) + f' | {ends} |')
        if not fast:
            L.append('\nNo fast-classed long request, so no baseline series.')
        L.append('')

    # ------------------------------------------------------------------------------------------------ telemetry by state
    tel = [c for c in req if c['tele_on'] and c['proc'] in macmon]
    if tel:
        L += ['## Telemetry by state (macmon, 100 ms; medians of the samples inside each window, then over requests)', '',
              'Prefill window = the request\'s start to its prefill\'s end; decode window = its first token (or the split arms\' decode call) to the last. MHz = '
              'macmon\'s GPU active frequency (residency-weighted).', '',
              '| depth | cell group | state | requests | decode MHz | decode active | decode GPU W | decode DCS W | decode RAM W | '
              'prefill MHz | prefill GPU W | GPU °C |', '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for dep in sorted({int(c['depth']) for c in tel}):
            for grp, sel in (('CTRL.p', lambda c: c['base'] == 'CTRL.p'), ('CTRL.u', lambda c: c['base'] == 'CTRL.u'),
                             ('other', lambda c: c['base'] not in ('CTRL.p', 'CTRL.u'))):
                for state in (False, True):
                    v = [c for c in tel if int(c['depth']) == dep and sel(c) and c['slow'] == state]
                    if not v:
                        continue
                    rows = []
                    for c in v:
                        s = macmon[c['proc']]
                        dw = (max(fl(c, 'decode_call_ms'), fl(c, 'prefill_end_ms')), fl(c, 'last_token_ms'))
                        pw = (fl(c, 'request_start_ms'), fl(c, 'prefill_end_ms'))
                        rows.append([window(s, *dw, 'gpu_freq_mhz'), window(s, *dw, 'gpu_active_ratio'), window(s, *dw, 'gpu_power'),
                                     window(s, *dw, 'dcs_power'), window(s, *dw, 'ram_power'), window(s, *pw, 'gpu_freq_mhz'),
                                     window(s, *pw, 'gpu_power'), window(s, *dw, 'gpu_temp')])
                    m = [med(r[i] for r in rows) for i in range(8)]
                    L.append(f'| {dep} | {grp} | {"slow" if state else "fast"} | {len(v)} | {f(m[0], 0)} | {f(m[1], 3)} | {f(m[2], 1)} | {f(m[3], 2)} | '
                             f'{f(m[4], 2)} | {f(m[5], 0)} | {f(m[6], 1)} | {f(m[7], 1)} |')
        L.append('')

    # ------------------------------------------------------------------------------------------------ canaries
    state = {(c['proc'], c['idx']): c['slow'] for c in req}
    kc = [k for k in kern if k['arm'] == 'CAN']
    if kc:
        L += ['## Canaries by state (CAN cells: pre = right after the prefill, post = right after the decode)', '',
              'chain: dependent FMAs per ns on one threadgroup (core clock); fma: GFLOP/s on the whole GPU (core clock x cores); read: '
              'GB/s over 1 GiB (memory). A core-clock drop slows chain and fma; a memory-side drop slows read alone.', '',
              '| when | kernel | fast median (n) | slow median (n) | slow / fast |', '|---|---|---:|---:|---:|']
        for when in ('pre', 'post'):
            for kname in ('chain', 'fma', 'read'):
                fa = [fl(k, 'rate') for k in kc if k['when'] == when and k['kernel'] == kname and state.get((k['proc'], k['idx'])) is False]
                sl = [fl(k, 'rate') for k in kc if k['when'] == when and k['kernel'] == kname and state.get((k['proc'], k['idx'])) is True]
                mf, ms = med(fa), med(sl)
                L.append(f'| {when} | {kname} | {f(mf, 3)} ({len(fa)}) | {f(ms, 3)} ({len(sl)}) | {f(ms / mf, 3) if mf and ms else "—"} |')
        warm = [k for k in kern if k['arm'] == 'WARM']
        if warm:
            L.append('\nProcess-start canaries (after load, before any request): ' + ', '.join(
                f'{kn} {f(med(fl(k, "rate") for k in warm if k["kernel"] == kn), 3)}' for kn in ('chain', 'fma', 'read')) + '.')
        wk = [k for k in kern if k['arm'] in ('E', 'F')]
        if wk:
            L += ['', 'Workloads by the state of the decode that followed:', '', '| arm | fast: rate, GPU ms | slow: rate, GPU ms |', '|---|---|---|']
            for a in ('E', 'F'):
                fa = [k for k in wk if k['arm'] == a and state.get((k['proc'], k['idx'])) is False]
                sl = [k for k in wk if k['arm'] == a and state.get((k['proc'], k['idx'])) is True]
                L.append(f'| {a} | {f(med(fl(k, "rate") for k in fa), 1)}, {f(med(fl(k, "gpu_ns") / 1e6 for k in fa), 1)} | '
                         f'{f(med(fl(k, "rate") for k in sl), 1)}, {f(med(fl(k, "gpu_ns") / 1e6 for k in sl), 1)} |')
        L.append('')

    # ------------------------------------------------------------------------------------------------ profiled cycles by label
    pp = [p for p in prof if p['when'] == 'prefix-generate']
    if pp and any(c['slow'] for c in kp):
        rows = []
        for lab in sorted({p['label'] for p in pp}):
            fa = [fl(p, 'per_step_us') for p in pp if p['label'] == lab and state.get((p['proc'], p['idx'])) is False]
            sl = [fl(p, 'per_step_us') for p in pp if p['label'] == lab and state.get((p['proc'], p['idx'])) is True]
            if med(fa) and med(sl):
                rows.append((med(sl) - med(fa), lab, med(fa), med(sl)))
        rows.sort(reverse=True)
        L += ['## The profiled generate() cycle before each request, by label, by the state of the request that followed', '',
              '| label | before fast (µs/step) | before slow | ratio |', '|---|---:|---:|---:|']
        L += [f'| {lab} | {mf:.1f} | {ms:.1f} | {ms / mf:.3f} |' for _, lab, mf, ms in rows[:12]]
        L.append('')

    # ------------------------------------------------------------------------------------------------ telemetry on/off
    if main:
        on, off = [c for c in main if c['tele_on']], [c for c in main if not c['tele_on']]
        L += ['## Does telemetry change the rate? (macmon on half of every cell\'s requests, drawn per request)', '',
              '| macmon | requests | slow rate (95%) | fast GPU ms | fast ratio |', '|---|---:|---|---:|---:|']
        for name, v in (('on', on), ('off', off)):
            fa = [c for c in v if not c['slow']]
            L.append(f'| {name} | {len(v)} | {rate(v)[1] if v else "—"} | {f(med(fl(c, "gpu_p50_127_ms") for c in fa))} | {f(med(c["ratio"] for c in fa), 4)} |')
        if on and off:
            a, b = sum(c['slow'] for c in on), sum(c['slow'] for c in off)
            L.append(f'\nFisher\'s exact (on against off): p = {f(fisher(a, len(on) - a, b, len(off) - b), 3)}.')
        L.append('')

    # ------------------------------------------------------------------------------------------------ powermetrics
    L += ['## macmon against powermetrics (GPU active frequency)', '']
    if pm:
        spec = importlib.util.spec_from_file_location('telemetry', HERE / 'telemetry.py')
        tm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tm)
        for pn, (txt, launch, err) in pm.items():
            samples, how = tm.parse_powermetrics(txt, launch)
            mm = [m for m in macmon.get(pn, []) if m.get('gpu_freq_mhz') is not None]
            good = [s for s in samples if s.get('gpu_freq_mhz') is not None]
            if len(good) < 10 or not mm:
                L.append(f'- process {pn}: {len(good)} powermetrics samples, {len(mm)} macmon samples: not enough to compare' +
                         (f' (stderr: {err.strip()[:120]})' if err.strip() else '') + '.')
                continue
            best = zero = None
            for lag in range(-1000, 1001, 20):
                pairs = []
                for s in good:
                    t = s['end_ms'] + lag
                    near = min(mm, key=lambda m: abs(m['recv_ms'] - t))
                    if abs(near['recv_ms'] - t) <= 60:
                        pairs.append((s['gpu_freq_mhz'], near['gpu_freq_mhz']))
                if len(pairs) > 10 and len({p for p, _ in pairs}) > 1 and len({m for _, m in pairs}) > 1:
                    cr = st.correlation([p for p, _ in pairs], [m for _, m in pairs])
                    if lag == 0:
                        zero = cr
                    if best is None or cr > best[0]:
                        best = (cr, lag, pairs)
            if best is None:
                L.append(f'- process {pn}: no overlap with varying frequency.')
                continue
            cr, lag, pairs = best
            dif = [m - p for p, m in pairs]
            L.append(f'- process {pn}: {len(good)} powermetrics samples (time base: {how}); best alignment at lag {lag} ms: correlation '
                     f'{cr:.3f} over {len(pairs)} paired samples, macmon - powermetrics median {med(dif):.0f} MHz, median |diff| '
                     f'{med([abs(x) for x in dif]):.0f} MHz' + (f'; at lag 0 (header time base): correlation {zero:.3f}' if zero is not None else '') + '.')
    else:
        L.append('Not run: `sudo -n -l` did not allow `/usr/bin/powermetrics --samplers gpu_power -i 100 -n 600` at the window start '
                 '(the maintainer\'s sudoers entry; see the README). macmon alone.')
    L.append('')

    # ------------------------------------------------------------------------------------------------ competitors
    if llama or mlx:
        L += ['## llama.cpp and MLX: one fresh process per request, no warm-up', '']
    if llama:
        tg = [r['generation_tok_s'] for r in llama if r.get('generation_tok_s')]
        m = med(tg)
        L += [f'llama-bench `-p 0 -n 128 -d {llama[0]["depth"]} -r 1 --no-warmup -fa on` (the depth prefill, the KV state saved to host '
              f'memory, then tg128):', '', '| process | macmon | tg tok/s | vs median | state | load | CI | thermal state |', '|---:|---|---:|---:|---|---|---:|---:|']
        for r in llama:
            v = r.get('generation_tok_s')
            L.append(f'| {r["n"]} | {"on" if r.get("telemetry") else "off"} | {f(v)} | {f((v / m - 1) * 100, 1) + "%" if v and m else "—"} | '
                     f'{("slow" if v < m * (1 - OTHER_SLOW) else "fast") if v and m else "—"} | {r["cov"].get("load", "")} | {r["cov"].get("ci_workers", "")} | '
                     f'{r["cov"].get("thermal_state", "")} |')
        if tg:
            ns = sum(1 for v in tg if v < m * (1 - OTHER_SLOW))
            lo, hi = wilson(ns, len(tg))
            L.append(f'\nMedian {f(m)} tok/s, spread {f((max(tg) / min(tg) - 1) * 100, 2)}%, slow {ns}/{len(tg)} ({lo:.0%}–{hi:.0%}).')
        L.append('')
    if mlx:
        g127 = [x['gap_p50_first127_ms'] for x in mlx]
        m = med(g127)
        L += ['MLX `mlx_fresh.py` (one stream_generate, no warm-up):', '',
              '| process | tokens | macmon | generation_tps (mlx_lm) | gap p50 ms (first 127) | vs median | state | tokens (128) | '
              'blocks of 128 (gap p50 / first block) |', '|---:|---:|---|---:|---:|---:|---|---|---|']
        for x in mlx:
            v, gaps = x['gap_p50_first127_ms'], x['gaps_ms']
            blocks = [med(gaps[b * 128:(b + 1) * 128]) for b in range(max(1, len(gaps) // 128))]
            L.append(f'| {x["run"]["n"]} | {x["generation_tokens"]} | {"on" if x["run"].get("telemetry") else "off"} | {f(x["generation_tps"])} | '
                     f'{f(v, 3)} | {f((v / m - 1) * 100, 1)}% | {"slow" if v > m * (1 + OTHER_SLOW) else "fast"} | {x["tokens_hash_128"]} | '
                     f'{", ".join(f(b / blocks[0], 3) for b in blocks) if len(blocks) > 1 else "—"} |')
        hs = {x['tokens_hash_128'] for x in mlx}
        L += ['', f'MLX token ids (first 128, greedy): {"identical in every run" if len(hs) == 1 else str(len(hs)) + " different hashes"}.', '']
        tm_ = [x for x in mlx if x['run']['n'] in macmon]
        if tm_:
            L += ['MLX decode-window telemetry: ' + '; '.join(
                f'n {x["run"]["n"]}: {f(window(macmon[x["run"]["n"]], x["first_token_epoch_ms"], x["last_token_epoch_ms"], "gpu_freq_mhz"), 0)} MHz, '
                f'{f(window(macmon[x["run"]["n"]], x["first_token_epoch_ms"], x["last_token_epoch_ms"], "gpu_power"), 1)} W' for x in tm_), '']
    if llama:
        tl = [r for r in llama if r['n'] in macmon]
        if tl:
            L += ['llama-bench telemetry (no per-token stamps: the 2 s before the process ended stand for its tg window): ' + '; '.join(
                f'n {r["n"]}: {f(window(macmon[r["n"]], r["started_epoch_ms"] + r["seconds"] * 1000 - 2500, r["started_epoch_ms"] + r["seconds"] * 1000 - 500, "gpu_freq_mhz"), 0)} MHz'
                for r in tl), '']

    # ------------------------------------------------------------------------------------------------ token hashes
    L += ['## Token-hash checks (same context, model and seed: every request must draw the reference\'s tokens)', '']
    for dep in sorted({int(c['depth']) for c in req}):
        hs = {}
        for c in req:
            if int(c['depth']) == dep:
                hs.setdefault(c['hash_128'], []).append(c['base'])
        L.append(f'- depth {dep}: {len(hs)} distinct first-128 hashes over {sum(len(v) for v in hs.values())} requests' +
                 ('' if len(hs) == 1 else ': ' + '; '.join(f'{h}: {sorted(set(v))} ({len(v)})' for h, v in hs.items())))
    bad = [c for c in req if c['same_as_reference'] == 'DIFFERENT']
    t1bad = [c for c in req if c['t1_check'].startswith('MISMATCH')]
    L.append(f'- against each process\'s reference request: {len(bad)} different' + ('' if not bad else ' (' + ', '.join(sorted({c["base"] for c in bad})) + ')') +
             f'; t1 CPU-twin check failures: {len(t1bad)}.')
    for dep, n in sorted({(c['depth'], c['n']) for c in req if int(c['n']) >= 512}):
        full = {c['hash_all'] for c in req if c['depth'] == dep and c['n'] == n}
        L.append(f'- {n}-token requests at {dep}: {len(full)} distinct full hashes.')
    L.append('')

    # ------------------------------------------------------------------------------------------------ mitigation
    if kp:
        cmean = st.fmean(fl(c, 'request_ms') for c in kp)
        L += ['## Mitigation judgement (complete-request latency including the arm\'s own cost; tokens unchanged)', '',
              f'Against CTRL.p: {len(kp)} requests, {a0} slow, mean request {cmean:.0f} ms.', '',
              '| cell | requests | slow | mean request ms | mean - CTRL.p | tokens = reference | verdict |', '|---|---:|---:|---:|---:|---:|---|']
        for s in specs:
            if s in ('CTRL.p', 'CTRL.u') or '.k' in s or '.n' in s or '.g' in s:
                continue
            v = group(s)
            mean = st.fmean(fl(c, 'request_ms') for c in v)
            k = sum(c['slow'] for c in v)
            same = all(c['same_as_reference'] in ('same', 'reference') for c in v)
            verdict = 'candidate' if same and k / len(v) < a0 / len(kp) and mean < cmean else ('tokens differ' if not same else 'no gain')
            L.append(f'| {s} | {len(v)} | {k} | {mean:.0f} | {mean - cmean:+.0f} | {sum(c["same_as_reference"] in ("same", "reference") for c in v)}/{len(v)} | {verdict} |')
        L += ['', 'A candidate needs a lower slow rate and a lower mean complete-request latency than CTRL.p, its own cost included, and '
                  'the reference tokens in every request. KV and sampler position are unchanged by construction (G decodes on a fork '
                  'that is closed; W truncates its empty-KV decode away; D and the workloads add no engine state). The per-arm counts '
                  'here are a screen; confirm a candidate on its own in a later window.', '']

    text = '\n'.join(L) + '\n'
    (out / 'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
