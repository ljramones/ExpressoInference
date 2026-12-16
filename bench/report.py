#!/usr/bin/env python3
"""Turn a bench/run.py output directory into report.md and results.json. Usage: python3 bench/report.py OUTPUT [--model GGUF]"""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
from checkpoint import compare  # noqa: E402  (the engine's llama.cpp gate: KL, max abs, RMS, top-1 within top-5)

INPUTS = json.loads((HERE / 'inputs.json').read_text())
VOCAB = 128256
# GGML block sizes: type id -> (elements per block, bytes per block)
BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}


# ---------------------------------------------------------------- GGUF tensor inventory

def gguf_tensors(path):
    """(name, type, elements) for every tensor, from the GGUF header."""
    with open(path, 'rb') as f:
        def read(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack('<' + fmt, f.read(n))
        def string():
            (n,) = read('Q')
            return f.read(n).decode('utf-8', 'replace')
        sizes = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        def value(t):
            if t == 8:
                return string()
            if t == 9:
                (inner,) = read('I'); (n,) = read('Q')
                return [value(inner) for _ in range(n)]
            return read(sizes[t])[0]
        if f.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        read('I')
        (tensors,) = read('Q'); (kvs,) = read('Q')
        for _ in range(kvs):
            string(); (t,) = read('I'); value(t)
        out = []
        for _ in range(tensors):
            name = string(); (dims,) = read('I'); shape = read('Q' * dims); (t,) = read('I'); read('Q')
            out.append((name, t, math.prod(shape)))
        return out


def tensor_bytes(t, elements):
    per, size = BLOCKS[t]
    return elements // per * size


def weight_inventory(model):
    by = {}
    for name, t, n in gguf_tensors(model):
        if name == 'token_embd.weight':
            continue  # gathered one row per token
        kind = name.split('.')[-2] if name.startswith('blk.') else name.split('.')[0]
        by[kind] = by.get(kind, 0) + tensor_bytes(t, n)
    return by


# ---------------------------------------------------------------- readers

def records(out):
    return [json.loads(line) for line in (out / 'runs.jsonl').read_text().splitlines()]


def revalidate(out, r):
    """A run flagged before sleep checks were timestamped (no sleep_events field): re-check its own time window.

    The old check compared counts of power-log lines, which also changes when the log rotates. Returns the reason the
    run is valid after all, or None."""
    p = r.get('power_after') or {}
    if r['valid'] or 'sleep_events' in r or r['exit'] != 0 or not p.get('on_ac') or p.get('powermode') != 2:
        return None
    end = (out / r['dir'] / 'stderr.log').stat().st_mtime
    start = end - r['seconds'] - 5
    log = subprocess.run(['pmset', '-g', 'log'], capture_output=True, text=True).stdout.splitlines()
    for line in log:
        if ' Sleep  ' in line or 'Wake  ' in line:
            try:
                stamp = time.mktime(time.strptime(line[:25], '%Y-%m-%d %H:%M:%S %z'))
            except ValueError:
                continue
            if start <= stamp <= end:
                return None
    return (f"no sleep or wake entry in the power log between {time.strftime('%H:%M:%S', time.localtime(start))} and "
            f"{time.strftime('%H:%M:%S', time.localtime(end))}; the old line-count check tripped on log rotation")


def canary(out, runs, suite):
    """In-run canary: kernels a campaign does not change, compared across runs. Every engine run with a profiled decode
    cycle is grouped by depth and tier (default or reproducible). Within a group, each canary kernel's GPU time per step
    is compared with the group's median. A deviation above the suite's canary_tolerance marks the run invalid. It catches
    a run whose whole GPU ran slow or fast (clocks, contention), which the run's own timings can't show. A group of one
    run has nothing to compare with; in a group of two, both runs fail when they differ by more than twice the tolerance.
    Returns {run dir: reason}."""
    kernels, tolerance = suite.get('canary_kernels', []), suite.get('canary_tolerance', 0.05)
    groups = {}
    for r in runs:
        path = out / r['dir'] / 'dispatch-profile.csv'
        if not kernels or not path.is_file() or not (s := summary(out, r)):
            continue
        times = {row.split(',')[0]: float(row.split(',')[3]) for row in path.read_text().splitlines()[1:]}
        tier = 'reproducible' if any('dynamisgpu.reproducible=true' in str(c) for c in r.get('command', [])) else 'default'
        groups.setdefault((s['depth'], tier), []).append((r, times))
    reasons = {}
    for members in groups.values():
        for kernel in kernels:
            values = [t[kernel] for _, t in members if kernel in t]
            if len(values) < 2:
                continue
            median = statistics.median(values)
            for r, t in members:
                if kernel in t and median and abs(t[kernel] / median - 1) > tolerance:
                    reasons.setdefault(r['dir'], []).append(f"{kernel} {100 * (t[kernel] / median - 1):+.1f}% against the median "
                                                            f"{median:,.1f} us of {len(values)} runs")
    return {d: '; '.join(v) for d, v in reasons.items()}


def summary(out, r):
    path = out / r['dir'] / 'summary.json'
    return json.loads(path.read_text()) if path.is_file() else None


def llama_bench(out, r):
    text = (out / r['dir'] / 'stdout.log').read_text()
    return json.loads(text[text.index('['):]) if '[' in text else []


def mlx_bench(out, r):
    m = re.search(r'Averages: prompt_tps=([\d.]+), generation_tps=([\d.]+), peak_memory=([\d.]+)', (out / r['dir'] / 'stdout.log').read_text())
    return dict(prompt=float(m.group(1)), decode=float(m.group(2)), peak_gb=float(m.group(3))) if m else None


def floats(path):
    a = array('f')
    a.frombytes(Path(path).read_bytes())
    return a


def med(values):
    return statistics.median(values) if values else None


def fmt(x, digits=1):
    return '—' if x is None else f'{x:,.{digits}f}'


# ---------------------------------------------------------------- report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--model', type=Path, default=os.environ.get('EXPRESSO_GGUF'))
    a = p.parse_args()
    out = a.out.resolve()
    env = json.loads((out / 'environment.json').read_text())
    runs = [r for r in records(out)]
    for r in runs:
        if reason := revalidate(out, r):
            r['revalidated'] = reason
    canaries = canary(out, [r for r in runs if r['valid'] or r.get('revalidated')], env.get('suite', {}))
    valid = [r for r in runs if (r['valid'] or r.get('revalidated')) and r['dir'] not in canaries]
    results = dict(environment=env, gates={}, invalid_runs=[r['dir'] for r in runs if r not in valid],
                   revalidated={r['dir']: r['revalidated'] for r in runs if r.get('revalidated')}, canary_failures=canaries)
    lines = ['# ExpressoInference benchmark report', '']
    m = env['machine']
    lines += [f"Machine: {m['chip']} ({m['gpu_cores']}-core GPU), {m['memory_bytes'] // 2**30} GiB, macOS {m['macos']} ({m['build']}), "
              f"{m['java']}. Power: {m['power']['source'].strip()}, powermode {m['power']['powermode']}.",
              f"Engine revision `{env['revision'][:12]}`{' (uncommitted changes)' if env['dirty'] else ''}, JAR SHA-256 `{env['engine']['jar_sha256'][:16]}…`. "
              f"llama.cpp `{env['oracle']['commit'][:12]}` ({env['oracle']['tag']}), built from source. "
              f"Checkpoint SHA-256 `{env['inputs']['model'][:16]}…`. Started {env['started']}, finished {env.get('finished', '—')}.", '']
    if results['invalid_runs']:
        lines += [f"**Invalid runs (excluded):** {', '.join(results['invalid_runs'])}", '']
    if canaries:
        lines += ['**Canary failures (excluded):** ' + '; '.join(f'`{d}`: {why}' for d, why in canaries.items()), '']
    if results['revalidated']:
        lines += ['**Revalidated runs (included):** ' + '; '.join(f'`{d}`: {why}' for d, why in results['revalidated'].items()), '']

    # Bandwidth and floors
    bw = None
    for r in valid:
        if r['section'] == 'bandwidth':
            mm = re.search(r'read_gb_s_median ([\d.]+)', (out / r['dir'] / 'stdout.log').read_text())
            bw = float(mm.group(1)) if mm else None
    model = a.model or (Path(os.environ['EXPRESSO_GGUF']) if 'EXPRESSO_GGUF' in os.environ else None)
    inventory = weight_inventory(model) if model else None
    weights = sum(inventory.values()) if inventory else None
    kv = INPUTS['engine']['kv_bytes_per_token']
    def floor_ms(depth, weight_bytes=None):
        if not bw or not (weight_bytes or weights):
            return None
        return ((weight_bytes or weights) + kv * (depth + 64)) / (bw * 1e9) * 1e3
    results['bandwidth_gb_s'] = bw
    results['weight_bytes_per_token'] = weights
    lines += ['## Machine lines', '',
              f"- Stream read bandwidth (MLX, 4 GiB): **{fmt(bw)} GB/s** median.",
              f"- Bytes per decode token: weights **{fmt(weights / 1e9 if weights else None, 3)} GB** (all tensors except the gathered embedding), "
              f"plus KV **{kv:,} B** per token of context.",
              '- Decode floor = (weights + KV at the mean decode position) / read bandwidth.', '']

    # Gates
    lines += ['## Gates', '']
    gate_rows = []
    for r in runs:
        if r['section'] != 'gates':
            continue
        d = out / r['dir']
        if r['name'].startswith('checkpoint-'):
            agreement = json.loads((d / 'run/agreement.json').read_text()) if (d / 'run/agreement.json').is_file() else {}
            passed = r['exit'] == 0 and all(x.get('passed', True) for x in agreement.values())
            identical = all(x.get('runner_bit_identical', False) for x in agreement.values() if 'runner_bit_identical' in x)
            gate_rows.append((r['name'], passed and identical,
                              f"{len(agreement)} positions; llama.cpp gates {'pass' if passed else 'FAIL'}; "
                              f"byte-identical to the frozen capture: {'yes' if identical else 'NO'}"))
            results['gates'][r['name']] = dict(passed=passed, identical=identical)
        elif r['name'].startswith('oracle-reference-'):
            name = r['name'].removeprefix('oracle-reference-')
            fixtures = Path(env.get('fixtures') or Path.home() / 'actions-runner/fixtures/expresso')
            engine_dir = next((out / x['dir'] / 'run' for x in runs if x['name'] == f'checkpoint-{name}'), None)
            rows, ok = [], r['exit'] == 0
            for f in sorted((d / 'logits').glob('logits-*.f32')) if ok else []:
                new = floats(f)
                old = compare(floats(fixtures / name / f.name), new)
                eng = compare(new, floats(engine_dir / f.name)) if engine_dir and (engine_dir / f.name).is_file() else None
                rows.append(dict(position=int(f.stem.split('-')[1]), new_vs_recorded=old, engine_vs_new=eng))
                ok = ok and eng is not None and eng['passed']
            worst = max((x['engine_vs_new']['kl_nats'] for x in rows if x['engine_vs_new']), default=None)
            drift = max((x['new_vs_recorded']['kl_nats'] for x in rows), default=None)
            gate_rows.append((r['name'], ok, f"{len(rows)} positions; engine within the llama.cpp gates against the source-built reference: "
                              f"{'yes' if ok else 'NO'} (worst KL {fmt(worst, 6) if worst is not None else '—'}); "
                              f"source-built vs recorded reference: max KL {fmt(drift, 6) if drift is not None else '—'}"))
            results['gates'][r['name']] = dict(passed=ok, positions=rows)
        elif r['name'] == 'tokenizer-parity':
            receipt = json.loads((d / 'receipt.json').read_text()) if (d / 'receipt.json').is_file() else {}
            ok = r['exit'] == 0 and receipt.get('matches_frozen_oracle_output') is True
            gate_rows.append((r['name'], ok, receipt.get('result', 'no receipt') +
                              (f"; character classes {receipt.get('character_class_transitions')} transitions; oracle output identical to the frozen receipt" if ok else '')))
            results['gates'][r['name']] = dict(passed=ok, receipt=receipt)
    lines += ['| Gate | Pass | Detail |', '|---|---|---|'] + [f'| {n} | {"yes" if ok else "**NO**"} | {t} |' for n, ok, t in gate_rows] + ['']

    # Engine sweep
    sweep = {}
    for r in valid:
        if r['section'] in ('sweep', 'repeats') and (s := summary(out, r)):
            sweep.setdefault(s['depth'], []).append((r, s))
    if sweep:
        depths = sorted(sweep)
        ms = {d: med([s['decode']['ms_per_token'] for _, s in sweep[d]]) for d in depths}
        # Smooth fit: decode time is linear in context (weights plus KV read per token).
        n = len(depths)
        mx_, my = sum(depths) / n, sum(ms.values()) / n
        slope = sum((d - mx_) * (ms[d] - my) for d in depths) / sum((d - mx_) ** 2 for d in depths) if n > 1 else 0
        icept = my - slope * mx_
        resid = {d: (ms[d] - (icept + slope * d)) / (icept + slope * d) * 100 for d in depths}
        results['sweep'] = {}
        lines += ['## Engine by depth (cooled)', '',
                  f"Median over runs at each depth. Fit: {icept:.3f} ms + {slope * 1000:.4f} µs × depth; the residual is each depth's distance from it.", '',
                  '| Depth | Runs | Prompt tok/s | Time to first token s | Decode tok/s | ms/token | GPU ms/token | Host ms/token | Floor % | Fit residual | p50 / p95 inter-token ms | KV high-water MiB | Peak footprint GB |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
        for d in depths:
            rs = sweep[d]
            dec = med([s['decode']['tok_s'] for _, s in rs])
            gpu = med([s['decode']['gpu_ms_per_token'] for _, s in rs])
            prompt = med([s['prompt']['tok_s'] for _, s in rs])
            ttft = med([s['prompt']['wall_ms'] / 1e3 for _, s in rs])
            gen = [s.get('generation') for _, s in rs if s.get('generation')]
            fl = floor_ms(d)
            foot = med([r['peak_footprint_bytes'] / 1e9 for r, _ in rs if r['peak_footprint_bytes']])
            row = dict(runs=len(rs), decode_tok_s=dec, ms_per_token=ms[d], gpu_ms_per_token=gpu, prompt_tok_s=prompt, ttft_s=ttft,
                       floor_ms=fl, floor_pct=fl / ms[d] * 100 if fl else None, fit_residual_pct=resid[d],
                       inter_token_p50=med([g['inter_token_ms_p50'] for g in gen]), inter_token_p95=med([g['inter_token_ms_p95'] for g in gen]),
                       kv_mib=med([s['kv']['high_water_mib'] for _, s in rs]), peak_footprint_gb=foot,
                       spread_pct=(max(s['decode']['tok_s'] for _, s in rs) - min(s['decode']['tok_s'] for _, s in rs)) / dec * 100 if len(rs) > 1 else None)
            results['sweep'][d] = row
            lines.append(f"| {d:,} | {len(rs)} | {fmt(prompt)} | {fmt(ttft, 2)} | {fmt(dec)} | {fmt(ms[d], 2)} | {fmt(gpu, 2)} | {fmt(ms[d] - gpu, 2)} | "
                         f"{fmt(row['floor_pct'])} | {resid[d]:+.2f}% | {fmt(row['inter_token_p50'], 2)} / {fmt(row['inter_token_p95'], 2)} | "
                         f"{fmt(row['kv_mib'], 0)} | {fmt(foot, 2)} |")
        lines += ['']
        spreads = {d: results['sweep'][d]['spread_pct'] for d in depths if results['sweep'][d]['spread_pct'] is not None}
        results['gates']['decode-spread'] = dict(passed=bool(spreads) and all(v <= 1 for v in spreads.values()), spread_pct=spreads)
        results['gates']['smooth-fit'] = dict(passed=all(abs(v) <= 2 for v in resid.values()), residual_pct=resid)
        lines += [f"- Repeat spread (max − min over median decode): " + ', '.join(f'{d:,}: {v:.2f}%' for d, v in spreads.items()) +
                  f" → gate ≤ 1%: **{'pass' if results['gates']['decode-spread']['passed'] else 'FAIL'}**",
                  f"- Largest fit residual: {max(abs(v) for v in resid.values()):.2f}% → gate ≤ 2%: "
                  f"**{'pass' if results['gates']['smooth-fit']['passed'] else 'FAIL'}**", '']

    # External comparison
    comp = {}
    for r in valid:
        if r['section'] == 'llama.cpp':
            for e in llama_bench(out, r):
                if e['n_gen'] and not e['n_prompt']:
                    comp.setdefault(('llama.cpp', e['n_depth']), {})['decode'] = e['avg_ts']
                if e['n_prompt'] and not e['n_gen']:
                    comp.setdefault(('llama.cpp', e['n_prompt']), {})['prompt'] = e['avg_ts']
        if r['section'] == 'mlx' and r['name'].startswith('single-') and (x := mlx_bench(out, r)):
            comp[('MLX', int(r['name'].split('-')[1]))] = x
        if r['section'] == 'mlx' and r['name'].startswith('batch4-') and (x := mlx_bench(out, r)):
            results['mlx_batch4'] = x
    sustained = {}
    for r in valid:
        if r['section'] == 'sustained' and r['name'].startswith('expresso-') and (s := summary(out, r)):
            sustained.setdefault(s['depth'], []).append(s['decode']['tok_s'])
        if r['section'] == 'sustained' and r['name'] == 'llama.cpp-decode':
            for e in llama_bench(out, r):
                if e['n_gen']:
                    # the last samples are the steady state
                    comp.setdefault(('llama.cpp', e['n_depth']), {})['sustained'] = med(e['samples_ts'][-2:])
    if comp or sweep:
        lines += ['## External comparison', '',
                  'Cooled unless marked sustained. Decode and prompt in tok/s. Floor % normalizes each engine by the bytes its format reads per token. '
                  'Our decode includes returning a full FP32 logit row to the host each step; llama-bench and MLX do not.', '',
                  '| Engine | Depth | Decode | Floor % | Prompt | Decode, sustained |', '|---|---:|---:|---:|---:|---:|']
        mlx_weights = INPUTS['mlx']['weight_bytes_per_token']
        for d in INPUTS['suite']['comparison_depths']:
            e = results.get('sweep', {}).get(d)
            sus = sustained.get(d, [])
            sus_v = med(sus[-2:]) if len(sus) >= 2 else None
            if e:
                lines.append(f"| ExpressoInference | {d:,} | {fmt(e['decode_tok_s'])} | {fmt(e['floor_pct'])} | {fmt(e['prompt_tok_s'])} | {fmt(sus_v)} |")
            l = comp.get(('llama.cpp', d), {})
            if l:
                fl = floor_ms(d)
                lines.append(f"| llama.cpp | {d:,} | {fmt(l.get('decode'))} | {fmt(fl * l['decode'] / 10 if fl and l.get('decode') else None)} | "
                             f"{fmt(l.get('prompt'))} | {fmt(l.get('sustained'))} |")
            x = comp.get(('MLX', d))
            if x:
                fl = floor_ms(d, mlx_weights)
                lines.append(f"| MLX 4-bit | {d:,} | {fmt(x['decode'])} | {fmt(fl * x['decode'] / 10 if fl else None)} | {fmt(x['prompt'])} | — |")
            results.setdefault('comparison', {})[d] = dict(expresso=e and {k: e[k] for k in ('decode_tok_s', 'floor_pct', 'prompt_tok_s')},
                                                           expresso_sustained=sus_v, llama_cpp=l, mlx=x)
        if results.get('mlx_batch4'):
            # mlx_lm.benchmark reports the batch's aggregate generation rate.
            lines += ['', f"MLX at batch 4, {INPUTS['suite']['comparison_depths'][0]:,} context: {fmt(results['mlx_batch4']['decode'])} tok/s aggregate "
                      f"({fmt(results['mlx_batch4']['decode'] / 4)} per stream)."]
        lines += ['']

    # Per-kernel floors
    prof = {}
    for r in valid:
        if r['section'] == 'profile' and (out / r['dir'] / 'dispatch-profile.csv').is_file():
            tier, depth = r['name'].rsplit('-', 1)
            rows = [l.split(',') for l in (out / r['dir'] / 'dispatch-profile.csv').read_text().splitlines()[1:]]
            prof[(tier, int(depth))] = (summary(out, r), {l[0]: float(l[3]) for l in rows})
    if prof and inventory:
        kinds = {'qgemm.skinny': ('attn_q', 'attn_output', 'output'), 'qgemm.skinny.q#k.kv': ('attn_k', 'attn_v'),
                 # Phase 3: DMK's one-row SKINNY entry (labels qgemm.skinny1.q4k / .q6k) serves the same projections
                 'qgemm.skinny#.q#k': ('attn_q', 'attn_output', 'output'),
                 # Phase 3: the RoPE + KV-write fold's projections (-Dexpresso.foldRopeKv=true)
                 'qgemm.skinny#.q#k.fold': ('attn_q',), 'qgemm.skinny.q#k.kv.fold-k': ('attn_k',),
                 'qgemm.skinny.q#k.kv.fold-v': ('attn_v',),
                 'qgemm.skinny.q#k.fused-up-gate': ('ffn_up', 'ffn_gate'), 'qgemm.skinny.q#k.down': ('ffn_down',),
                 # the reproducible tier runs every projection, including the vocabulary head, through TILED
                 'qgemm.tiled': ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_up', 'ffn_gate', 'ffn_down', 'output')}
        lines += ['## Per-kernel time and floor', '',
                  'Per-dispatch GPU times from a profiled decode cycle (each dispatch in its own encoder), scaled so they sum to the '
                  'unprofiled GPU time per token. Weights stream from memory each step (4.6 GB per token, far beyond the 36 MB system cache), '
                  'so these are cold reads. Floor = bytes / read bandwidth; norms, rope, KV writes and the attention combine are latency-bound.', '']
        for (tier, depth), (s, per) in sorted(prof.items()):
            total = sum(per.values())
            unprofiled = s['decode']['gpu_ms_per_token'] * 1e3 if s else total
            scale = unprofiled / total if total else 1
            lines += [f"**{tier} tier, depth {depth:,}** (unprofiled GPU {unprofiled / 1e3:.2f} ms/token, decode {fmt(s['decode']['tok_s'] if s else None)} tok/s)", '',
                      '| Dispatch label | µs/token (scaled) | Floor µs | Share of floor |', '|---|---:|---:|---:|']
            rows = []
            for label, us in per.items():
                bytes_ = sum(inventory.get(k, 0) for k in kinds.get(label, ()))
                if label.startswith('attention.decode'):
                    bytes_ = kv * (depth + 64)
                fl = bytes_ / (bw * 1e9) * 1e6 if bw and bytes_ else 0
                rows.append((label, us * scale, fl))
            for label, us, fl in sorted(rows, key=lambda x: -x[1]):
                lines.append(f"| {label} | {us:,.0f} | {fl:,.0f} | {fmt(fl / us * 100 if fl else None)}{'%' if fl else ''} |")
            results.setdefault('kernels', {})[f'{tier}-{depth}'] = rows
            lines += ['']

    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    (out / 'results.json').write_text(json.dumps(results, indent=2, default=str) + '\n')
    print(out / 'report.md')


if __name__ == '__main__':
    main()
