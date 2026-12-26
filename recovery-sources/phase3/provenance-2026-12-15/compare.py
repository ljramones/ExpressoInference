#!/usr/bin/env python3
"""Compare two Phase 3 provenance records (provenance.sh output; the maintainer's gate amendment, 2026-12-15).

The verdict is decided by the compiler inputs only (the maintainer, 2026-12-15 08:10):
  - per pipeline (pipelines.tsv): the exact source bytes (source_sha256), the entry point, the specialization constants
    and the executable format: the set of these must be equal;
  - the compile options (compile-options.json: the prepended lines, math mode, fp32 functions, the language version as
    the runtime uses it, the DynamisGPU version, jar, native library and dynamis_metal.m they come from);
  - the per-resource hashes (resources.tsv and other-resources.tsv: path, bytes, sha256).
Printed but never in the verdict or the exit status:
  - SECONDARY: the offline-compiled .metallib hashes (pipelines and resources) and the offline compile command;
  - WARNING: any toolchain identity difference (toolchain.json: macOS ProductVersion and BuildVersion, the runtime Metal
    compiler's bundle versions, the GPU driver, the offline toolchain) - macOS updates are frozen until the release tag;
  - NOTE: route membership (the modes and runs that created a pipeline), the bundle names and the source origin;
  - context: commits, jar hashes, dates.
Missing or unparsed input fails closed: each such problem is a difference in the verdict (INPUT ERROR), as is a table
whose sha256 differs from its record.json aggregate.
Usage: compare.py A B    Last line: "PROVENANCE IDENTICAL" (exit 0) or "PROVENANCE DIFFERS: N" (exit 1).
"""
import hashlib
import json
import sys
from pathlib import Path

TABLES = {
    'resources.tsv': ['path', 'bytes', 'sha256', 'metallib_sha256'],
    'other-resources.tsv': ['artifact', 'path', 'bytes', 'sha256', 'metallib_sha256'],
    'pipelines.tsv': ['entry', 'specialization', 'origin', 'source_sha256', 'source_bytes', 'format', 'metallib_sha256',
                      'bundle', 'modes', 'runs'],
}
JSONS = ('compile-options.json', 'toolchain.json', 'record.json')
SECONDARY_OPTIONS = {'offline_equivalent'}      # compile-options.json keys about the offline compile, not the runtime's


class Report:
    def __init__(self):
        self.verdict, self.secondary, self.warnings, self.notes, self.context = [], [], [], [], []


def load(d, rep, tag):
    """Each file of record d, parsed; any problem is an INPUT ERROR in the verdict."""
    out = {}
    if not d.is_dir():
        rep.verdict.append(f'INPUT ERROR {tag}: no record directory {d.name}')
        return None
    for name in JSONS:
        f = d / name
        try:
            out[name] = (json.loads(f.read_text()), f.read_bytes())
            if not isinstance(out[name][0], dict):
                raise ValueError('not an object')
        except OSError as e:
            rep.verdict.append(f'INPUT ERROR {tag}: {name}: {type(e).__name__}: {e.strerror}')
            out[name] = None
        except ValueError as e:
            rep.verdict.append(f'INPUT ERROR {tag}: {name}: {type(e).__name__}: {e}')
            out[name] = None
    for name, header in TABLES.items():
        f = d / name
        try:
            raw = f.read_bytes()
            lines = raw.decode().split('\n')
            if lines[-1] != '':
                raise ValueError('no final newline')
            lines = lines[:-1]
            if not lines or lines[0].split('\t') != header:
                raise ValueError(f'header {lines[0].split(chr(9)) if lines else None} != {header}')
            rows = [l.split('\t') for l in lines[1:]]
            bad = [i + 2 for i, r in enumerate(rows) if len(r) != len(header) or any(c == '' for c in r)]
            if bad:
                raise ValueError(f'malformed rows at lines {bad[:5]}')
            if not rows:
                raise ValueError('no rows')
            out[name] = ([dict(zip(header, r)) for r in rows], raw)
        except OSError as e:
            rep.verdict.append(f'INPUT ERROR {tag}: {name}: {type(e).__name__}: {e.strerror}')
            out[name] = None
        except (ValueError, UnicodeDecodeError) as e:
            rep.verdict.append(f'INPUT ERROR {tag}: {name}: {type(e).__name__}: {e}')
            out[name] = None
    rec = out.get('record.json')
    if rec:
        ag = rec[0].get('aggregates', {})
        for name in list(TABLES) + ['compile-options.json', 'toolchain.json']:
            if out.get(name) is None:
                continue
            h = hashlib.sha256(out[name][1]).hexdigest()
            if ag.get(name) != h:
                rep.verdict.append(f'INPUT ERROR {tag}: {name} sha256 {h[:16]} != record.json aggregate {str(ag.get(name))[:16]}')
    return out


def flat(o, prefix=''):
    if isinstance(o, dict):
        r = {}
        for k, v in o.items():
            r.update(flat(v, f'{prefix}{k}.'))
        return r
    return {prefix[:-1]: json.dumps(o, sort_keys=True)}


def keyed(rows, key, tag, name, rep):
    out = {}
    for r in rows:
        k = tuple(r[c] for c in key)
        if k in out:
            rep.verdict.append(f'INPUT ERROR {tag}: {name}: duplicate key {k}')
        out[k] = r
    return out


def resources(name, key, A, B, rep):
    a, b = keyed(A[name][0], key, 'A', name, rep), keyed(B[name][0], key, 'B', name, rep)
    for k in sorted(set(a) | set(b)):
        label = ':'.join(k)
        if k not in b:
            rep.verdict.append(f'DIFF {name}: {label}: only in A (sha256 {a[k]["sha256"][:16]})')
        elif k not in a:
            rep.verdict.append(f'DIFF {name}: {label}: only in B (sha256 {b[k]["sha256"][:16]})')
        else:
            for c in ('bytes', 'sha256'):
                if a[k][c] != b[k][c]:
                    rep.verdict.append(f'DIFF {name}: {label}: {c} {a[k][c]} -> {b[k][c]}')
            if a[k]['metallib_sha256'] != b[k]['metallib_sha256']:
                rep.secondary.append(f'SECONDARY {name}: {label}: metallib {a[k]["metallib_sha256"]} -> {b[k]["metallib_sha256"]}')


def pipelines(A, B, rep):
    ident = ('entry', 'specialization', 'source_sha256', 'format')
    a = keyed(A['pipelines.tsv'][0], ident, 'A', 'pipelines.tsv', rep)
    b = keyed(B['pipelines.tsv'][0], ident, 'B', 'pipelines.tsv', rep)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    # for readable lines, pair an A-only identity with one B-only identity: the same entry, constants and origin path (the
    # source changed), else the same entry, source and format (the constants changed); each pair is one difference
    origin = lambda r: r['origin'].split(' #')[0]
    paired_a, paired_b = set(), set()
    for same in (lambda x, y: x['specialization'] == y['specialization'] and origin(x) == origin(y),
                 lambda x, y: x['source_sha256'] == y['source_sha256'] and x['format'] == y['format']):
        for ka in only_a:
            if ka in paired_a:
                continue
            ra = a[ka]
            mate = [kb for kb in only_b if kb not in paired_b and b[kb]['entry'] == ra['entry'] and same(ra, b[kb])]
            if len(mate) != 1:
                continue
            kb = mate[0]
            paired_a.add(ka)
            paired_b.add(kb)
            rb = b[kb]
            what = []
            if ra['source_sha256'] != rb['source_sha256']:
                what.append(f'source {ra["source_sha256"]} -> {rb["source_sha256"]}')
            if ra['specialization'] != rb['specialization']:
                what.append(f'specialization {ra["specialization"]} -> {rb["specialization"]}')
            if ra['format'] != rb['format']:
                what.append(f'format {ra["format"]} -> {rb["format"]}')
            rep.verdict.append(f'DIFF pipeline {ra["entry"]} [{ra["specialization"]}] {origin(ra)}: {", ".join(what)}')
    for side, only, rows, paired in (('A', only_a, a, paired_a), ('B', only_b, b, paired_b)):
        for k in only:
            if k in paired:
                continue
            r = rows[k]
            rep.verdict.append(f'DIFF pipeline only in {side}: {r["entry"]} [{r["specialization"]}] source {r["source_sha256"][:16]} '
                               f'{r["format"]} ({origin(r)}; modes {r["modes"]})')
    for k in sorted(set(a) & set(b)):
        ra, rb = a[k], b[k]
        label = f'{ra["entry"]} [{ra["specialization"]}] {ra["source_sha256"][:16]}'
        if ra['metallib_sha256'] != rb['metallib_sha256']:
            rep.secondary.append(f'SECONDARY pipeline {label}: metallib {ra["metallib_sha256"]} -> {rb["metallib_sha256"]}')
        for c in ('modes', 'runs', 'bundle', 'origin'):
            if ra[c] != rb[c]:
                rep.notes.append(f'NOTE pipeline {label}: {c} {ra[c]} -> {rb[c]}')


def options(A, B, rep):
    fa, fb = flat(A['compile-options.json'][0]), flat(B['compile-options.json'][0])
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k, '(absent)'), fb.get(k, '(absent)')
        if va != vb:
            line = f'compile-options.json {k}: {va} -> {vb}'
            if k.split('.')[0] in SECONDARY_OPTIONS:
                rep.secondary.append('SECONDARY ' + line)
            else:
                rep.verdict.append('DIFF ' + line)


def toolchain(A, B, rep):
    fa, fb = flat(A['toolchain.json'][0]), flat(B['toolchain.json'][0])
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k, '(absent)'), fb.get(k, '(absent)')
        if va != vb:
            rep.warnings.append(f'WARNING toolchain {k}: {va} -> {vb}')


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-1])
        print('PROVENANCE DIFFERS: 1 (usage)')
        return 1
    da, db = Path(argv[1]), Path(argv[2])
    rep = Report()
    A, B = load(da, rep, 'A'), load(db, rep, 'B')
    print(f'provenance compare: A = {da.name}, B = {db.name}')
    if A and B:
        if A.get('record.json') and B.get('record.json'):
            ca, cb = flat(A['record.json'][0].get('context', {})), flat(B['record.json'][0].get('context', {}))
            for k in sorted(set(ca) | set(cb)):
                if ca.get(k) != cb.get(k):
                    rep.context.append(f'context {k}: {ca.get(k, "(absent)")} -> {cb.get(k, "(absent)")}')
        for name, key in (('resources.tsv', ('path',)), ('other-resources.tsv', ('artifact', 'path'))):
            if A.get(name) and B.get(name):
                resources(name, key, A, B, rep)
        if A.get('pipelines.tsv') and B.get('pipelines.tsv'):
            pipelines(A, B, rep)
        if A.get('compile-options.json') and B.get('compile-options.json'):
            options(A, B, rep)
        if A.get('toolchain.json') and B.get('toolchain.json'):
            toolchain(A, B, rep)
    if A and B and all(A.get(n) for n in TABLES) and all(B.get(n) for n in TABLES):
        print(f'pipelines: A {len(A["pipelines.tsv"][0])}, B {len(B["pipelines.tsv"][0])}; resources: A {len(A["resources.tsv"][0])}, '
              f'B {len(B["resources.tsv"][0])}; other resources: A {len(A["other-resources.tsv"][0])}, B {len(B["other-resources.tsv"][0])}')
    for title, lines in (('Context (not compared)', rep.context),
                         ('Verdict: compiler inputs and resource hashes', rep.verdict),
                         ('SECONDARY: offline-compiled hashes (not in the verdict)', rep.secondary),
                         ('WARNINGS: toolchain identity (not in the verdict; macOS updates are frozen until the release tag)', rep.warnings),
                         ('NOTES: route membership, bundles, origins (not in the verdict)', rep.notes)):
        print(f'== {title}: {len(lines)}')
        for line in lines:
            print('  ' + line)
    n = len(rep.verdict)
    if n == 0:
        print('PROVENANCE IDENTICAL')
        return 0
    print(f'PROVENANCE DIFFERS: {n}')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:          # fail closed: never a silent pass
        print(f'INPUT ERROR: {type(e).__name__}: {e}')
        print('PROVENANCE DIFFERS: 1')
        sys.exit(1)
