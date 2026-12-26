"""Report of the load follow-up (run.sh). Attribution only, no verdict: it prints each phase's time per build.
Fails closed (last line "LOAD PHASES FAIL: ..."): a run with a nonzero exit, no complete line or no JSON; a method-timing run
whose recording is unreadable or lacks a method that must run in that build. Otherwise the last line is "LOAD PHASES: COMPLETE".
Method timing gives, per method, its invocation count and average; total = count x average. Nesting: MetalGraph.<init>
contains the kernels' creation (pipelines), weights (repack, range check, upload), fusedQkv, embeddingTable, the KV cache and
prepareDecodePipelines; upload contains its allocate; the pipeline total contains the eager pipelines."""
import json, re, statistics as st, subprocess, sys
from pathlib import Path
OUT = Path(sys.argv[1])
fails = []
def iso(s):
    m = re.fullmatch(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?', s)
    if not m: raise ValueError(s)
    h, mi, se = m.groups()
    return (int(h or 0) * 3600 + int(mi or 0) * 60 + float(se or 0)) * 1e3
def timing(jfr):
    p = subprocess.run(['jfr', 'print', '--json', '--events', 'jdk.MethodTiming', str(jfr)], capture_output=True, text=True)
    if p.returncode != 0: raise RuntimeError(p.stderr[:200])
    best = {}
    for e in json.loads(p.stdout)['recording']['events']:
        v = e['values']; m = v['method']
        key = (m['type']['name'].replace('/', '.'), m['name'], m.get('descriptor', ''))
        n = v['invocations']
        tot = n * iso(v['average']) if n else 0.0
        if key not in best or n >= best[key][0]: best[key] = (n, tot)
    agg = {}
    for (t, name, desc), (n, tot) in best.items():
        short = t.split('.')[-1] + '.' + name
        a = agg.setdefault(short, {'n': 0, 'ms': 0.0, 'max_ms': 0.0})
        a['n'] += n; a['ms'] += tot; a['max_ms'] = max(a['max_ms'], tot)
    return agg
try:
    runs = [json.loads(l) for l in (OUT / 'runs.jsonl').read_text().splitlines() if l.strip()]
except Exception as e:  # noqa: BLE001
    print(f'LOAD PHASES FAIL: runs.jsonl missing or unparsed ({type(e).__name__})'); sys.exit(1)
if len(runs) != 7: fails.append(f'{len(runs)} runs, expected 7')
rec = {}
for r in runs:
    try:
        d = json.loads((OUT / f'{r["name"]}.json').read_text()); log = (OUT / f'{r["name"]}.log').read_text()
    except Exception as e:  # noqa: BLE001
        fails.append(f'{r["name"]}: record or log missing ({type(e).__name__})'); continue
    if r['exit'] != 0 or 'LOADPHASES_COMPLETE' not in log: fails.append(f'{r["name"]}: exit {r["exit"]}')
    t = None
    if r['jfr'] == 'yes':
        try: t = timing(OUT / f'{r["name"]}.jfr')
        except Exception as e:  # noqa: BLE001
            fails.append(f'{r["name"]}: recording unreadable ({e})'); continue
        need = ['MetalProvider$Adapter.open', 'MetalDriver.pipeline', 'MetalDriver.allocate', 'MetalGraph.<init>', 'MetalGraph.upload',
                'MetalGraph.weight', 'GgufBlocks.fromGgml', 'PagedKvCache.create']
        if r['arm'] == 'p3-final':
            need += ['MetalGraph.fusedQkv', 'MetalGraph.embeddingTable', 'Gguf.stacked']
            if 'eagerPipelines=false' not in r['props']: need += ['MetalGraph.prepareDecodePipelines']
        miss = [m for m in need if m not in t or t[m]['n'] == 0]
        if miss: fails.append(f'{r["name"]}: no timing for {miss}')
    rec[r['name']] = (r, d, t)
if fails:
    for f in fails: print('FAIL: ' + f)
    print(f'LOAD PHASES FAIL: {len(fails)} finding(s)'); sys.exit(1)

def group(arm, props_has=None, props_not=None, jfr='yes'):
    out = []
    for r, d, t in rec.values():
        if r['arm'] != arm or r['jfr'] != jfr: continue
        if props_has and props_has not in r['props']: continue
        if props_not and props_not in r['props']: continue
        out.append((d, t))
    return out
cols = [('2b', group('p3-2b')), ('qualified', group('p3-final', props_not='eagerPipelines=false')),
        ('qualified, eager off', group('p3-final', props_has='eagerPipelines=false'))]
def med(vals): return st.median(vals) if vals else None
def row(label, f):
    cells = []
    for _, g in cols:
        vals = [f(d, t) for d, t in g]
        vals = [v for v in vals if v is not None]
        cells.append(med(vals))
    d = None if cells[0] is None or cells[1] is None else cells[1] - cells[0]
    fmt = lambda x: '—' if x is None else (f'{x:,.0f}' if isinstance(x, float) else str(x))
    print(f'| {label} | ' + ' | '.join(fmt(c) for c in cells) + f' | {fmt(d)} |')
def ms(name, key='ms'): return lambda d, t: (t.get(name, {}).get(key) if t and name in t else 0.0) if key == 'ms' else (t[name]['n'] if t and name in t else 0)
def cnt(name): return lambda d, t: float(t[name]['n']) if t and name in t else 0.0
print('Method timing (JFR, JDK 25), medians over the runs of each build; ms unless a count. Δ = qualified − 2b.')
print()
print('| Phase | 2b | qualified | qualified, eager pipelines off | Δ |')
print('|---|---:|---:|---:|---:|')
row('open, wall (harness)', lambda d, t: d['open_ms'])
row('  GGUF open + validation (engine counter)', lambda d, t: d['load_open_validate_ms'])
row('  device open (MetalProvider$Adapter.open)', ms('MetalProvider$Adapter.open'))
row('  MetalGraph constructor (outermost)', lambda d, t: t['MetalGraph.<init>']['max_ms'])
row('    pipeline creation, all (MetalDriver.pipeline)', ms('MetalDriver.pipeline'))
row('      count', cnt('MetalDriver.pipeline'))
row('    eager decode pipelines (prepareDecodePipelines, incl. their pipeline creation)', ms('MetalGraph.prepareDecodePipelines'))
row('    buffer allocation, all (MetalDriver.allocate)', ms('MetalDriver.allocate'))
row('      count', cnt('MetalDriver.allocate'))
row('    repack, all (GgufBlocks.fromGgml)', ms('GgufBlocks.fromGgml'))
row('      repack counted by the engine (weight() only)', lambda d, t: d['load_repack_ms'])
row('    upload, all (MetalGraph.upload, incl. its allocation)', ms('MetalGraph.upload'))
row('      count', cnt('MetalGraph.upload'))
row('      upload counted by the engine', lambda d, t: d['load_upload_ms'])
row('    fused q|k|v copies (fusedQkv: stacked repack + upload)', ms('MetalGraph.fusedQkv'))
row('      of which the stacked repack (Gguf.stacked)', ms('Gguf.stacked'))
row('    embedding table (embeddingTable: repack + upload + kernel)', ms('MetalGraph.embeddingTable'))
row('    KV cache (PagedKvCache.create)', ms('PagedKvCache.create'))
row('    C2.4 NSG classes (DecodeAttention.prepare)', ms('DecodeAttention.prepare'))
row('    reconstruction range check (engine counter)', lambda d, t: d['load_range_ms'])
row('  prefillReconstruction', ms('MetalGraph.prefillReconstruction'))
print()
print('Without JFR (the instrumentation\'s cost): ' + '; '.join(
    f'{r["arm"]} open {d["open_ms"]:,.0f} ms (engine total {d["load_total_ms"]:,.0f})' for r, d, t in rec.values() if r['jfr'] == 'no'))
print('Runs: ' + '; '.join(f'{r["name"]} open {d["open_ms"]:,.0f} ms' for r, d, t in rec.values()))
print('LOAD PHASES: COMPLETE')
