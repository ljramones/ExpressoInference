"""Item B (2026-12-14): flatten a metal-shader-profiler-intervals export to TSV rows (start_ns, dur_ns, shader name,
pipeline label), refs resolved; same parser as phase3/trace-analyze.py.  usage: shader-rows.py IN.xml OUT.tsv"""
import sys
import xml.etree.ElementTree as ET


def rows(path):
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
            for g in c.iter():
                if g is not c and 'id' in g.attrib:
                    cache[g.attrib['id']] = (g.tag, (g.text or '').strip(), g.attrib.get('fmt', ''))
            r.append(v)
        out.append(r)
        el.clear()
    return out


with open(sys.argv[2], 'w') as f:
    for r in rows(sys.argv[1]):
        start, dur = int(r[0][1]), int(r[1][1])
        name = r[2][2] or r[2][1]
        pso = r[4][2] or r[4][1] if len(r) > 4 else ''
        f.write(f'{start}\t{dur}\t{name}\t{pso}\n')
