#!/usr/bin/env python3
"""Item C: judge a Maven test run from its surefire XML, failing closed (the maintainer's rule, 12:55).

Usage: check-surefire.py REPORTS_DIR [--require CLASS#METHOD ...] [--min-tests N] [--copy DEST]

Passes only if every TEST-*.xml parses, at least N test cases ran (default 1), none failed or errored, and every required
case is present and passed (not skipped). Prints the totals, each failed or errored case, and the required cases' status.
--copy copies the XML files into DEST (the evidence). Any error, missing file or unparsed result exits non-zero.
"""
import argparse
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reports')
    ap.add_argument('--require', nargs='*', default=[])
    ap.add_argument('--min-tests', type=int, default=1)
    ap.add_argument('--copy')
    a = ap.parse_args()
    reports = Path(a.reports)
    files = sorted(reports.glob('TEST-*.xml'))
    if not files:
        print(f'FAIL: no TEST-*.xml in {reports}')
        return 1
    cases = {}
    bad = []
    for f in files:
        try:
            root = ET.parse(f).getroot()
        except Exception as e:  # an unparsed report is a failure
            print(f'FAIL: cannot parse {f}: {e}')
            return 1
        for c in root.iter('testcase'):
            name = f"{c.get('classname', '?').rsplit('.', 1)[-1]}#{c.get('name', '?').split('(')[0]}"
            state = 'passed'
            if c.find('failure') is not None:
                state = 'failure'
            elif c.find('error') is not None:
                state = 'error'
            elif c.find('skipped') is not None:
                state = 'skipped'
            cases.setdefault(name, []).append(state)
            if state in ('failure', 'error'):
                bad.append((name, state))
    n = sum(len(v) for v in cases.values())
    counts = {s: sum(v.count(s) for v in cases.values()) for s in ('passed', 'failure', 'error', 'skipped')}
    print(f'{len(files)} report files, {n} test cases: ' + ', '.join(f'{k} {v}' for k, v in counts.items()))
    ok = True
    if n < a.min_tests:
        print(f'FAIL: {n} test cases, at least {a.min_tests} required')
        ok = False
    for name, state in bad:
        print(f'FAIL: {name} {state}')
        ok = False
    for req in a.require:
        states = cases.get(req)
        if not states:
            print(f'FAIL: required {req} did not run')
            ok = False
        elif any(s != 'passed' for s in states):
            print(f'FAIL: required {req}: {states}')
            ok = False
        else:
            print(f'required {req}: passed ({len(states)}x)')
    if a.copy:
        dest = Path(a.copy)
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
