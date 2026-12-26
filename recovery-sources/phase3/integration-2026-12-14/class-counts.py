"""Per-class test counts of the integrated Metal suite against each source branch's own full Metal run (Phase 3
integration, 2026-12-14): a merge that lost a test class or cases shows here. Reads only GPU-module classes
(org.dynamisengine.nn.gpu.*). For each class: the integration's tests and each source's; flags a class some source ran
that the integration didn't, and a class with fewer tests than a source. Informational table plus a verdict (fails
closed on unreadable input or a missing class; fewer tests is flagged for review, since a branch's own commits can
legitimately restructure tests, so it is listed, not failed).

Usage: class-counts.py INTEGRATION_DIR NAME=DIR [NAME=DIR ...]
"""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def counts(d):
    out = {}
    files = sorted(Path(d).glob('TEST-*.xml'))
    if not files:
        raise SystemExit(f'no reports in {d}')
    for f in files:
        r = ET.parse(f).getroot()
        name = r.get('name', '')
        if not name.startswith('org.dynamisengine.nn.gpu.'):
            continue
        out[name.rsplit('.', 1)[-1]] = (int(r.get('tests')), int(r.get('skipped')))
    return out


def main():
    mine = counts(sys.argv[1])
    src = {}
    for a in sys.argv[2:]:
        n, d = a.split('=', 1)
        src[n] = counts(d)
    names = sorted(set(mine) | set().union(*(s.keys() for s in src.values())))
    missing, fewer = [], []
    print('| class | integration | ' + ' | '.join(src) + ' |')
    print('|---|---:|' + '---:|' * len(src))
    for c in names:
        m = mine.get(c)
        row = [f'{m[0]}' if m else '-']
        for n, s in src.items():
            row.append(f'{s[c][0]}' if c in s else '-')
            if c in s and m is None:
                missing.append(f'{c} (in {n})')
            elif c in s and m[0] < s[c][0]:
                fewer.append(f'{c}: {m[0]} < {n} {s[c][0]}')
        if any(c in s and (m is None or s[c][0] != m[0]) for s in src.values()):
            print(f'| {c} | ' + ' | '.join(row) + ' |')
    print(f'\n{len(mine)} GPU classes in the integration; totals: integration {sum(v[0] for v in mine.values())}, '
          + ', '.join(f'{n} {sum(v[0] for v in s.values())}' for n, s in src.items()))
    print('(table rows: only the classes whose counts differ from some source)')
    for x in fewer:
        print(f'review: fewer tests than a source: {x}')
    for x in missing:
        print(f'failed: class missing from the integration: {x}')
    print('CLASSES PASS' if not missing else f'CLASSES FAIL: {len(missing)}')
    return 0 if not missing else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print(f'failed: class-counts.py error: {e!r}')
        print('CLASSES FAIL: 1')
        sys.exit(1)
