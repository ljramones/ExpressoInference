#!/usr/bin/env python3
"""Phase 3 level-2 SKINNY test (the maintainer, 2026-12-14 10:00): one table of the transfer ratio per kernel family.

Inputs:
  LEVEL2       Level2Probe's level2-report.txt (or a log holding its LEVEL2 lines)
  --shapes-on  a log of CacheBoundaryProbe#shapes with the one-row entry (the default route)
  --shapes-off the same with -Ddynamismlkernels.skinny1=false (the generic SKINNY)
  --shapes-flat the same with -Ddynamismlkernels.skinny1.geometry=false (a geometry build's 256-thread entry): then arm
               skinny1's #shapes delta is flat - off and skinny1g's on - off; without it, every arm's is on - off
  --ab         CodegenHandPortProbe#ab's codegen-report.txt (o without the residual: slang-skinny1 against slang-skinny)
Per family and arm: the standalone delta (the probe's own GEMV-alone cells; and #shapes on - off, #ab where given), the
level-2 delta (the GEMV between its producer and consumer, one command buffer), and transfer = level-2 / standalone.
Deltas are arm minus the first arm (negative: faster). Writes markdown to stdout, or to --out.

Usage: level2-collate.py LEVEL2 [--shapes-on LOG] [--shapes-off LOG] [--ab REPORT] [--out FILE]
"""
import argparse
import re
from pathlib import Path

SHAPES_CELL = {'qkv': 'q|k|v fused 6144x4096 Q4_K', 'o': 'o 4096x4096 Q4_K (residual)', 'head': 'head 128256x4096 Q6_K'}


def level2(path):
    cells, deltas, families = {}, {}, {}
    for line in Path(path).read_text().splitlines():
        line = line[line.find('LEVEL2'):] if 'LEVEL2' in line else line
        f = [x.strip() for x in line.split(' | ')]
        if line.startswith('LEVEL2-FAMILY '):
            families[f[0].split()[1]] = line
        elif line.startswith('LEVEL2-DELTA ') and len(f) == 7 and not f[3].startswith('paired'):
            deltas[(f[0].split()[1], f[1], f[2])] = float(f[3])
        elif line.startswith('LEVEL2 ') and len(f) == 8 and f[3].isdigit():
            cells[(f[0].split()[1], f[1], f[2])] = dict(n=int(f[3]), median=float(f[4]), p10=float(f[5]), p90=float(f[6]))
    return cells, deltas, families


def shapes(path):
    """GEMV-SHAPES cells of a #shapes log: name -> us per call (the last measurement of each name)."""
    rows = {}
    if not path:
        return rows
    for line in Path(path).read_text().splitlines():
        if '|' not in line or line.startswith('GEMV-SHAPES') or line.startswith('(discarded)'):
            continue
        f = [x.strip() for x in line.split(' | ')]
        if len(f) >= 6 and f[0] in SHAPES_CELL.values():
            try:
                rows[f[0]] = float(f[3])
            except ValueError:
                pass
    return rows


def ab(path):
    """Each one-row arm's delta against the generic SKINNY brackets, from the CODEGEN summary: level-2 arm name -> us."""
    out = {}
    if not path:
        return out
    for line in Path(path).read_text().splitlines():
        m = re.match(r'^slang-(skinny1g?) \| ([\d.]+) \| ([+-][\d.]+) \|', line)
        if m:
            out[m.group(1)] = float(m.group(3))
    return out


def fmt(v, signed=True):
    return '—' if v is None else (f'{v:+.2f}' if signed else f'{v:.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('level2')
    ap.add_argument('--shapes-on')
    ap.add_argument('--shapes-off')
    ap.add_argument('--shapes-flat')
    ap.add_argument('--ab')
    ap.add_argument('--out')
    a = ap.parse_args()
    cells, deltas, families = level2(a.level2)
    on, off, flat, o_ab = shapes(a.shapes_on), shapes(a.shapes_off), shapes(a.shapes_flat), ab(a.ab)
    arms = sorted({arm for (_, kind, arm) in deltas})
    base = sorted({arm for (_, _, arm) in cells} - set(arms))
    L = ['# Level-2 SKINNY: transfer ratio per kernel family', '',
         f'Source: `{a.level2}`. Deltas are arm minus `{base[0] if base else "?"}`, µs per call (negative: faster); the probe\'s are '
         'medians of paired per-rep differences, unprofiled command-buffer GPU time, cold weights. Transfer = level-2 delta / standalone delta.', '']
    L += ['| Family | Arm | Standalone (probe) | Standalone (#shapes on − off) | Standalone (#ab, o no residual) | Level-2 | '
          'Transfer (probe) | Transfer (#shapes) |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for fam in ('qkv', 'o', 'head'):
        for arm in arms:
            s = deltas.get((fam, 'standalone', arm))
            l2 = deltas.get((fam, 'level2', arm))
            if s is None and l2 is None:
                continue
            cell = SHAPES_CELL[fam]
            # the default route's run (on) is the geometry entry in a geometry build, whose 256-thread entry is flat
            route = flat if (arm == 'skinny1' and flat) else on
            sh = route[cell] - off[cell] if cell in route and cell in off else None
            abd = o_ab.get(arm) if fam == 'o' else None
            t = l2 / s if s not in (None, 0) and l2 is not None else None
            ts = l2 / sh if sh not in (None, 0) and l2 is not None else None
            L.append(f'| {fam} | {arm} | {fmt(s)} | {fmt(sh)} | {fmt(abd)} | {fmt(l2)} | {fmt(t, False)} | {fmt(ts, False)} |')
    L += ['', '## Cells (µs per command buffer: median, p10–p90, n)', '', '| Family | Kind | Arm | Median | p10 | p90 | n |',
          '|---|---|---|---:|---:|---:|---:|']
    for (fam, kind, arm), c in cells.items():
        L.append(f'| {fam} | {kind} | {arm} | {c["median"]:.2f} | {c["p10"]:.2f} | {c["p90"]:.2f} | {c["n"]} |')
    if families:
        L += ['', '## Families', ''] + [f'- `{v}`' for v in families.values()]
    text = '\n'.join(L) + '\n'
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
