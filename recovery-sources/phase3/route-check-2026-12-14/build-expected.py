"""Build qualification/expected-routes.json from the route check of the qualification arm (Larry 23:22, item 3).

Inputs: ROUTE_DIR/<arm>-<mode>-<depth><suffix>.json for mode in (default, fast-exact), depth in (4096, 32768), as written
by RouteCheck (suffix "" for the plain path, "-mask" for -Droute.eog=mask). Fails closed (exit 1, nothing written) on:
a missing or unparsed file, profiled steps other than 32, steps that differ, a numeric mode other than expected, a route
state that differs between the two depths of a mode, or a DEFAULT-mode route that is not the intended one:
  norms.fastRoute() true; at least one QuantizedGemm with skinny1Route() true, and every such one with skinny1Geometry()
  true; every QuantizedGemm with fusedQ4k true holds upgate g1c; decodeAttention.kernels() METAL;
  graph.fusedQkvLayers() 16 (the stacked q|k|v on by default); per step qgemm.skinny1g.* > 0, no flat qgemm.skinny1.*
  and no generic 'qgemm.skinny', attention.decode.v2 = 32, norm.rms = 64.
FAST_EXACT is recorded as measured; its differences from DEFAULT are printed for the report (not judged here).
The judged state paths: every DMK object's route members (Norms fastRoute(); QuantizedGemm skinny1Route(),
skinny1Geometry(), upgate, fusedQ4k, packedSingle; DecodeAttention kernels(), supported) and the graph's layer counts.
Usage: build-expected.py ROUTE_DIR ARM SUFFIX OUT_JSON
"""
import json
import sys
from pathlib import Path

R, ARM, SUF, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
MODES = {'default': 'DEFAULT', 'fast-exact': 'FAST_EXACT'}
MEMBERS = {'Norms': ('fastRoute()',), 'QuantizedGemm': ('skinny1Route()', 'skinny1Geometry()', 'upgate', 'fusedQ4k', 'packedSingle'),
           'DecodeAttention': ('kernels()', 'supported')}
TOP = ('graph.fusedQkvLayers()', 'graph.singleRowQkvLayers()', 'graph.foldedLayers()')
fails = []


def fail_now(msg):
    print('BUILD EXPECTED FAIL: ' + msg)
    sys.exit(1)


def load(mode, depth):
    p = R / f'{ARM}-{mode}-{depth}{SUF}.json'
    try:
        d = json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001
        fail_now(f'{p.name}: missing or unparsed ({type(e).__name__})')
    if d.get('profiled_steps') != 32 or d.get('steps_identical') is not True:
        fail_now(f'{p.name}: profiled steps {d.get("profiled_steps")}, identical {d.get("steps_identical")}')
    if d.get('numeric_mode') != MODES[mode]:
        fail_now(f'{p.name}: numeric mode {d.get("numeric_mode")}, expected {MODES[mode]}')
    return d


def paths(state):
    out = {}
    for field, v in state.items():
        if isinstance(v, dict) and v.get('class') in MEMBERS:
            for m in MEMBERS[v['class']]:
                if m in v and v[m] != 'absent':
                    out[f'{field}.{m}'] = v[m]
    for k in TOP:
        if k in state and state[k] != 'absent':
            out[k] = state[k]
    return out


def intended(name, state, labels):
    s = paths(state)
    if s.get('norms.fastRoute()') is not True:
        fails.append(f'{name}: norms.fastRoute() is {s.get("norms.fastRoute()")}')
    q = {k.split('.')[0] for k in s if k.endswith('.skinny1Route()')}
    if not any(s.get(f'{f}.skinny1Route()') is True for f in q):
        fails.append(f'{name}: no QuantizedGemm takes skinny1')
    for f in q:
        if s.get(f'{f}.skinny1Route()') is True and s.get(f'{f}.skinny1Geometry()') is not True:
            fails.append(f'{name}: {f}.skinny1Geometry() is {s.get(f"{f}.skinny1Geometry()")}')
        if s.get(f'{f}.fusedQ4k') is True and f'{f}.upgate' in s and s[f'{f}.upgate'] != 'g1c':
            fails.append(f'{name}: {f}.upgate is {s[f"{f}.upgate"]!r}')
    if s.get('decodeAttention.kernels()') != 'METAL':
        fails.append(f'{name}: decodeAttention.kernels() is {s.get("decodeAttention.kernels()")}')
    if s.get('graph.fusedQkvLayers()') != 16:
        fails.append(f'{name}: graph.fusedQkvLayers() is {s.get("graph.fusedQkvLayers()")}, expected 16')
    if sum(n for k, n in labels.items() if k.startswith('qgemm.skinny1g.')) == 0:
        fails.append(f'{name}: no qgemm.skinny1g.* per step')
    bad = {k: n for k, n in labels.items() if k.startswith('qgemm.skinny1.') or k == 'qgemm.skinny'}
    if bad:
        fails.append(f'{name}: flat or generic SKINNY per step {bad}')
    if labels.get('attention.decode.v2') != 32 or labels.get('norm.rms') != 64:
        fails.append(f'{name}: attention.decode.v2 {labels.get("attention.decode.v2")}, norm.rms {labels.get("norm.rms")} per step')


modes = {}
for mode, key in MODES.items():
    files = {depth: load(mode, depth) for depth in (4096, 32768)}
    s4, s32 = paths(files[4096]['state']), paths(files[32768]['state'])
    if s4 != s32:
        fail_now(f'{mode}: the route state differs between 4096 and 32768: '
                 f'{ {k: (s4.get(k), s32.get(k)) for k in set(s4) | set(s32) if s4.get(k) != s32.get(k)} }')
    if mode == 'default':
        for depth, d in files.items():
            intended(f'{ARM} default {depth}{SUF}', d['state'], d['labels_per_step'])
    modes[key] = {'state': s4, 'labels_per_step': {str(depth): d['labels_per_step'] for depth, d in files.items()}}
for f in fails:
    print('FAIL: ' + f)
if fails:
    print(f'BUILD EXPECTED FAIL: {len(fails)} intended route(s) not taken in the default mode; nothing written')
    sys.exit(1)
d, fx = modes['DEFAULT'], modes['FAST_EXACT']
print('FAST_EXACT against DEFAULT (recorded as measured, not judged here):')
for k in sorted(set(d['state']) | set(fx['state'])):
    if d['state'].get(k) != fx['state'].get(k):
        print(f'  state {k}: default {d["state"].get(k)!r}, fast exact {fx["state"].get(k)!r}')
for depth in ('4096', '32768'):
    a, b = d['labels_per_step'][depth], fx['labels_per_step'][depth]
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print(f'  labels {depth} {k}: default {a.get(k)}, fast exact {b.get(k)}')
OUT.write_text(json.dumps({'format': 1, 'source': f'route check of {ARM}{" (EOG mask)" if SUF else ""}', 'modes': modes}, indent=1) + '\n')
print(f'EXPECTED ROUTES WRITTEN: {OUT.name} ({len(d["state"])} DEFAULT state paths, {len(fx["state"])} FAST_EXACT)')
