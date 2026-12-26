"""Item 2 (the maintainer, 2026-12-13 19:50): read the Metal System Traces of decode at 4K (trace-decode.py) for each arm.

  Encoder level (metal-gpu-intervals): the GPU intervals per command buffer; decode steps are the command buffers whose GPU
  busy time is 5-40 ms. Per arm: the median step busy time, and the median idle gap from one step's end to the next step's
  start (pipelining hides the host when that gap is ~0).
  Shader level (metal-shader-profiler-intervals, only when the template had the shader timeline on): sampled execution per
  shader name over the decode steps' span, in us per step, so arms can be compared kernel by kernel in situ, unprofiled.

usage: trace-analyze.py TRACE_DIR    (exports the tables next to each NAME.trace if missing; writes TRACE_DIR/analysis.md)
Run it outside timing windows: the export is CPU-heavy.
"""
import re
import statistics as st
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])


def export(trace, schema, out):
    if not out.is_file() or out.stat().st_size == 0:
        x = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        with open(out, 'w') as f:
            subprocess.run(['xcrun', 'xctrace', 'export', '--input', str(trace), '--xpath', x], stdout=f, check=True)
    return out


def rows(path):
    """Rows as lists of (tag, raw text, fmt), refs resolved."""
    cache, out = {}, []
    for _, el in ET.iterparse(path, events=('end',)):
        if el.tag != 'row':
            continue
        r = []
        for c in el:
            if 'ref' in c.attrib:
                r.append(cache[c.attrib['ref']])
                continue
            v = (c.tag, (c.text or '').strip(), c.attrib.get('fmt', ''))
            if 'id' in c.attrib:
                cache[c.attrib['id']] = v
            for g in c.iter():   # nested ids (formatted labels) can be referenced later
                if g is not c and 'id' in g.attrib:
                    cache[g.attrib['id']] = (g.tag, (g.text or '').strip(), g.attrib.get('fmt', ''))
            r.append(v)
        out.append(r)
        el.clear()
    return out


L = [f'# Metal System Trace of decode at 4K ({d.name})', '']
shader_tables = {}
for trace in sorted(d.glob('*.trace')):
    name = trace.stem
    gpu = rows(export(trace, 'metal-gpu-intervals', d / f'{name}-gpu.xml'))
    cbs = defaultdict(lambda: [float('inf'), 0.0, 0.0])
    for r in gpu:
        start, dur = int(r[0][1]), int(r[1][1])
        cb = next((x[1] for x in r if x[0] == 'metal-command-buffer-id'), None)
        depth = next((x[1] for x in r if x[0] == 'metal-nesting-level'), '0')
        if depth != '0':
            continue
        c = cbs[cb]
        c[0] = min(c[0], start); c[1] = max(c[1], start + dur); c[2] += dur
    seq = sorted(cbs.values())
    steps = [(s, e, busy) for s, e, busy in seq if 5e6 <= busy <= 40e6]
    gaps = [steps[i + 1][0] - steps[i][1] for i in range(len(steps) - 1)]
    small = [g for g in gaps if g < 50e6]   # gaps inside a cycle, not between cycles
    L += [f'## {name}', '', f'- command buffers: {len(seq)}; decode steps (5–40 ms busy): {len(steps)}',
          f'- step GPU busy, median: {st.median([b for _, _, b in steps]) / 1e6:.3f} ms' if steps else '- no steps found',
          f'- idle from one step\'s end to the next step\'s start, median: {st.median(small) / 1e3:.1f} µs '
          f'(p90 {sorted(small)[int(0.9 * (len(small) - 1))] / 1e3:.1f} µs, {len(small)} gaps)' if small else '- no gaps', '']
    sh_path = export(trace, 'metal-shader-profiler-intervals', d / f'{name}-shader.xml')
    sh = rows(sh_path)
    if sh and steps:
        # only samples inside a decode step's command buffer; the timeline is sampled, so a kernel's figure is its share
        # of the in-step samples times the median step busy time
        import bisect
        starts = [s0 for s0, _, _ in steps]
        per = defaultdict(float)
        for r in sh:
            start, dur = int(r[0][1]), int(r[1][1])
            i = bisect.bisect_right(starts, start) - 1
            if i >= 0 and start <= steps[i][1]:
                per[re.sub(r' \(\d+\)$', '', r[2][2] or r[2][1])] += dur
        total = sum(per.values()) or 1
        busy = st.median([b for _, _, b in steps]) / 1e3
        shader_tables[name] = {k: v / total * busy for k, v in per.items()}
if shader_tables:
    names = sorted({k for t in shader_tables.values() for k in t}, key=lambda k: -max(t.get(k, 0) for t in shader_tables.values()))
    arms = list(shader_tables)
    L += ['## Shader timeline: µs per decode step by shader (share of in-step samples × median step GPU busy; in situ, unprofiled)', '',
          '| Shader | ' + ' | '.join(arms) + ' |', '|---|' + '---:|' * len(arms)]
    for k in names[:40]:
        L.append(f'| {k} | ' + ' | '.join(f'{shader_tables[a].get(k, 0):.1f}' for a in arms) + ' |')
else:
    L += ['No shader timeline in these traces (the template had it off): encoder-level only.']
(d / 'analysis.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
