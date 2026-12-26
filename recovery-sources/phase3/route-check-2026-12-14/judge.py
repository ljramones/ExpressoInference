"""Route check judge (Larry 2026-12-14 23:22, item 2a). Fails closed: a missing or unparsed file, a profiled step count
other than STEPS, steps that differ, or any expected fast route not taken by the integrated default is a failure.

Steps (corrected 2026-12-15 00:15, after the first run; disclosed): a step's ROUTE labels are its labels without
"embed/embedding" (the device-side token gather that only a pipelined step has; the first step and a step that takes a new
KV page run unpipelined without it). Every step's route labels must equal the most common set ("steps_identical"); the
gather is counted, not judged. The first run judged all labels against step 1, the page-taking step, and failed every file.
Expected for the integrated default (p3-integ, -Dexpresso.fusedQkv=true, default mode) at 4096 and 32768:
  - Norms: fastRoute() true (every decode norm is RMS, no residual, n = 4096: the fast kernel's shape);
  - every QuantizedGemm with skinny1Route() true also has skinny1Geometry() true, and at least one has skinny1Route() true;
  - every QuantizedGemm that has an 'upgate' field holds 'g1c' where its fusedQ4k is true;
  - DecodeAttention kernels() METAL;
  - per step: qgemm.skinny1g.* dispatches > 0, no qgemm.skinny1.* (flat) and no plain 'qgemm.skinny' (generic) dispatch,
    attention.decode.v2 = 32, norm.rms = 64.
The morning SKINNY arm (p3-s1) and fast-exact are reported, with the per-step label differences against the integrated
default; they are not judged.
Last line: "ROUTES AS INTENDED" or "ROUTE CHECK FAIL: ...". Exit 0 / 1.
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
STEPS = 32
fails, notes = [], []


def load(name):
    p = R / name
    try:
        d = json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001 - any failure to read counts as a failure
        fails.append(f'{name}: missing or unparsed ({type(e).__name__})')
        return None
    if d.get('profiled_steps') != STEPS:
        fails.append(f'{name}: {d.get("profiled_steps")} profiled steps, expected {STEPS}')
    if 'embed_steps' not in d or 'steps_differing' not in d:
        fails.append(f'{name}: written by the first RouteCheck (no embed_steps / steps_differing): rerun')
    if d.get('steps_identical') is not True:
        fails.append(f'{name}: the steps\' route labels differ: {d.get("steps_differing")}')
    return d


def show(name, d):
    print(f'## {name}: numeric mode {d.get("numeric_mode")}, depth {d.get("depth")}; steps {d.get("profiled_steps")}, '
          f'route labels identical on every step: {d.get("steps_identical")}; steps with the token gather (embed/embedding, '
          f'pipelined steps only): {d.get("embed_steps")}')
    for k, v in sorted(d.get('state', {}).items()):
        print(f'  state {k}: {v}')
    for k, v in sorted(d.get('labels_per_step', {}).items()):
        print(f'  per step {v:4d}  {k}')
    print()


def judge_integ(name, d):
    st, lab = d.get('state', {}), d.get('labels_per_step', {})
    norms = [v for v in st.values() if isinstance(v, dict) and v.get('class') == 'Norms']
    if not norms:
        fails.append(f'{name}: no Norms object found')
    for v in norms:
        if v.get('fastRoute()') is not True:
            fails.append(f'{name}: Norms fastRoute() is {v.get("fastRoute()")} (fast RMS route refused)')
    q = {k: v for k, v in st.items() if isinstance(v, dict) and v.get('class') == 'QuantizedGemm'}
    if not any(v.get('skinny1Route()') is True for v in q.values()):
        fails.append(f'{name}: no QuantizedGemm takes the one-row SKINNY route')
    for k, v in q.items():
        if v.get('skinny1Route()') is True and v.get('skinny1Geometry()') is not True:
            fails.append(f'{name}: {k} skinny1Geometry() is {v.get("skinny1Geometry()")} (geometry refused)')
        if v.get('fusedQ4k') is True and 'upgate' in v and v['upgate'] != 'g1c':
            fails.append(f'{name}: {k} up+gate variant is {v["upgate"]!r}, not g1c (g1c refused)')
    if not any(v.get('fusedQ4k') is True and v.get('upgate') == 'g1c' for v in q.values()):
        notes.append(f'{name}: no QuantizedGemm with fusedQ4k true holds upgate g1c (see the state lines)')
    da = [v for v in st.values() if isinstance(v, dict) and v.get('class') == 'DecodeAttention']
    if not da or any(v.get('kernels()') != 'METAL' for v in da):
        fails.append(f'{name}: DecodeAttention kernels {[v.get("kernels()") for v in da]}, expected METAL')
    if sum(n for k, n in lab.items() if k.startswith('qgemm.skinny1g.')) == 0:
        fails.append(f'{name}: no qgemm.skinny1g.* dispatch per step')
    bad = {k: n for k, n in lab.items() if k.startswith('qgemm.skinny1.') or k == 'qgemm.skinny'}
    if bad:
        fails.append(f'{name}: flat one-row or generic SKINNY dispatches per step: {bad}')
    if lab.get('attention.decode.v2') != 32:
        fails.append(f'{name}: attention.decode.v2 per step {lab.get("attention.decode.v2")}, expected 32')
    if lab.get('norm.rms') != 64:
        fails.append(f'{name}: norm.rms per step {lab.get("norm.rms")}, expected 64')


def diff(a_name, a, b_name, b):
    la, lb = a.get('labels_per_step', {}), b.get('labels_per_step', {})
    keys = sorted(set(la) | set(lb))
    rows = [(k, la.get(k, 0), lb.get(k, 0)) for k in keys if la.get(k, 0) != lb.get(k, 0)]
    print(f'## per-step label differences, {a_name} against {b_name}' + ('' if rows else ': none'))
    for k, x, y in rows:
        print(f'  {k}: {x} vs {y}')
    print()


files = {}
for arm in ('p3-integ', 'p3-s1'):
    for mode, depth in (('default', 4096), ('default', 32768), ('fast-exact', 4096)):
        n = f'{arm}-{mode}-{depth}.json'
        files[n] = load(n)
for n, d in files.items():
    if d is not None:
        show(n, d)
for depth in (4096, 32768):
    n = f'p3-integ-default-{depth}.json'
    if files.get(n) is not None:
        judge_integ(n, files[n])
for mode, depth in (('default', 4096), ('default', 32768), ('fast-exact', 4096)):
    a, b = files.get(f'p3-integ-{mode}-{depth}.json'), files.get(f'p3-s1-{mode}-{depth}.json')
    if a is not None and b is not None:
        diff(f'p3-integ {mode} {depth}', a, f'p3-s1 {mode} {depth}', b)
for n in notes:
    print('NOTE: ' + n)
for f in fails:
    print('FAIL: ' + f)
print('ROUTES AS INTENDED' if not fails else f'ROUTE CHECK FAIL: {len(fails)} finding(s)')
sys.exit(0 if not fails else 1)
