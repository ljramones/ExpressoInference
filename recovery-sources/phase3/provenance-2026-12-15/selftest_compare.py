#!/usr/bin/env python3
"""Self-test of compare.py (the maintainer, 2026-12-15 08:10) on a real record: copies of RECORD with one change each.

  1 the record against itself                     -> PROVENANCE IDENTICAL, exit 0
  2 one pipeline source hash changed              -> PROVENANCE DIFFERS, exit 1
  3 one specialization constant changed           -> PROVENANCE DIFFERS, exit 1
  4 only one offline-compiled hash changed        -> PROVENANCE IDENTICAL, exit 0, a SECONDARY line
  5 only the macOS build changed                  -> PROVENANCE IDENTICAL, exit 0, a WARNING line
  6 one resource hash changed                     -> PROVENANCE DIFFERS, exit 1
  7 a table edited without its record.json seal   -> PROVENANCE DIFFERS, exit 1 (INPUT ERROR)
  8 pipelines.tsv missing                         -> PROVENANCE DIFFERS, exit 1 (INPUT ERROR)
A changed copy is resealed (record.json aggregates recomputed) as a genuine record would be, except in case 7.
Usage: selftest_compare.py RECORD SCRATCH_DIR    (exit 0: every case as expected)
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEALED = ('resources.tsv', 'other-resources.tsv', 'pipelines.tsv', 'compile-options.json', 'toolchain.json')


def reseal(d):
    rec = json.loads((d / 'record.json').read_text())
    for f in SEALED:
        rec['aggregates'][f] = hashlib.sha256((d / f).read_bytes()).hexdigest()
    (d / 'record.json').write_text(json.dumps(rec, indent=1, sort_keys=True) + '\n')


def flip(h):
    return h[:-1] + ('0' if h[-1] != '0' else '1')


def edit_tsv(d, name, pick, change):
    lines = (d / name).read_text().split('\n')
    header = lines[0].split('\t')
    for i in range(1, len(lines) - 1):
        row = dict(zip(header, lines[i].split('\t')))
        if pick(row):
            before = lines[i]
            change(row)
            lines[i] = '\t'.join(row[c] for c in header)
            (d / name).write_text('\n'.join(lines))
            return f'{name} line {i + 1}: {before[:60]}...'
    raise SystemExit(f'no row to change in {name}')


def change_constant(row):
    spec = row['specialization']
    if spec == '-':
        row['specialization'] = '0=100003'
    else:
        k, v = spec.split(',')[0].split('=')     # a value no other row uses
        row['specialization'] = ','.join([f'{k}={int(v) + 100003}'] + spec.split(',')[1:])


def main():
    record, scratch = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    keep = [f for f in ('resources.tsv', 'other-resources.tsv', 'pipelines.tsv', 'compile-options.json', 'toolchain.json', 'record.json')]

    def copy(name):
        d = scratch / name
        d.mkdir()
        for f in keep:
            shutil.copy2(record / f, d / f)
        return d

    cases = []
    cases.append(('1 identical (the record against itself)', record, 0, 'PROVENANCE IDENTICAL', None, ''))
    d = copy('source-hash')
    what = edit_tsv(d, 'pipelines.tsv', lambda r: True, lambda r: r.update(source_sha256=flip(r['source_sha256'])))
    reseal(d)
    cases.append(('2 one pipeline source hash changed', d, 1, 'PROVENANCE DIFFERS: 1', 'DIFF pipeline', what))
    d = copy('constant')
    what = edit_tsv(d, 'pipelines.tsv', lambda r: r['specialization'] != '-', change_constant)
    reseal(d)
    cases.append(('3 one specialization constant changed', d, 1, 'PROVENANCE DIFFERS: 1', 'specialization', what))
    d = copy('offline-hash')
    what = edit_tsv(d, 'pipelines.tsv', lambda r: len(r['metallib_sha256']) == 64, lambda r: r.update(metallib_sha256=flip(r['metallib_sha256'])))
    reseal(d)
    cases.append(('4 only one offline-compiled hash changed', d, 0, 'PROVENANCE IDENTICAL', 'SECONDARY pipeline', what))
    d = copy('macos-build')
    tc = json.loads((d / 'toolchain.json').read_text())
    tc['macos']['BuildVersion'] = tc['macos']['BuildVersion'] + 'x'
    (d / 'toolchain.json').write_text(json.dumps(tc, indent=1, sort_keys=True) + '\n')
    reseal(d)
    cases.append(('5 only the macOS build changed', d, 0, 'PROVENANCE IDENTICAL', 'WARNING toolchain macos.BuildVersion', 'toolchain.json macos.BuildVersion'))
    d = copy('resource-hash')
    what = edit_tsv(d, 'resources.tsv', lambda r: r['path'].endswith('.spv'), lambda r: r.update(sha256=flip(r['sha256'])))
    reseal(d)
    cases.append(('6 one resource hash changed', d, 1, 'PROVENANCE DIFFERS: 1', 'DIFF resources.tsv', what))
    d = copy('unsealed')
    what = edit_tsv(d, 'pipelines.tsv', lambda r: True, lambda r: r.update(modes=r['modes'] + ',x'))
    cases.append(('7 table edited without its seal', d, 1, 'PROVENANCE DIFFERS: 1', 'INPUT ERROR B: pipelines.tsv sha256', what))
    d = copy('missing')
    (d / 'pipelines.tsv').unlink()
    cases.append(('8 pipelines.tsv missing', d, 1, 'PROVENANCE DIFFERS', 'INPUT ERROR B: pipelines.tsv', 'pipelines.tsv deleted'))

    ok_all = True
    report = []
    for title, b, want_rc, want_last, want_line, what in cases:
        r = subprocess.run([sys.executable, '-I', str(HERE / 'compare.py'), str(record), str(b)], capture_output=True, text=True)
        lines = r.stdout.strip().splitlines()
        last = lines[-1] if lines else ''
        ok = r.returncode == want_rc and last.startswith(want_last) and (want_line is None or any(want_line in l for l in lines))
        if want_last == 'PROVENANCE IDENTICAL':
            ok = ok and last == 'PROVENANCE IDENTICAL'
        ok_all &= ok
        report.append(f'{"PASS" if ok else "FAIL"}  {title}: exit {r.returncode}, "{last}"' + (f'; change: {what}' if what else ''))
        shown = [l.strip() for l in lines if l.strip().startswith(('DIFF', 'SECONDARY', 'WARNING', 'INPUT ERROR', 'NOTE'))]
        for l in shown[:3]:
            report.append(f'        {l}')
        (scratch / f'case-{title.split()[0]}.out').write_text(r.stdout + r.stderr)
    report.append(f'compare.py self-test: {"ALL PASS" if ok_all else "FAILED"} ({len(cases)} cases)')
    print('\n'.join(report))
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
