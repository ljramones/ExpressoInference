"""EagerPipelinesHardwareTest judged from its surefire XML (Phase 3 integration, 2026-12-14), fail closed: one report, its
test passed (no failure, error or skip), and exactly EXPECT case lines "eager pipelines, ..." in its output, each with 0
pipelines created in the request's single-row steps and 0 in the decode appends.
Usage: eager-judge.py REPORTS_DIR [EXPECT]"""
import glob
import re
import sys
from xml.etree import ElementTree as ET

LINE = re.compile(r"eager pipelines, (.*?): (\d+) created at open .*?, (\d+) in the prompt's (\d+) passes .*?, "
                  r"(\d+) in the request's (\d+) single-row steps (\[.*?\]), (\d+) in (\d+) decode appends (\[.*?\]); (\d+) tokens")


def main():
    d, expect = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16
    fails = []
    fs = glob.glob(d + '/TEST-*EagerPipelinesHardwareTest.xml')
    if len(fs) != 1:
        print(f'failed: {len(fs)} EagerPipelinesHardwareTest reports in {d}')
        print('EAGER FAIL: 1')
        return 1
    r = ET.parse(fs[0]).getroot()
    cases = list(r.iter('testcase'))
    if r.get('tests') != '1' or r.get('failures') != '0' or r.get('errors') != '0' or r.get('skipped') != '0' or len(cases) != 1:
        fails.append(f"report: tests {r.get('tests')}, failures {r.get('failures')}, errors {r.get('errors')}, skipped {r.get('skipped')}")
    text = "\n".join((e.text or "") for e in r.iter() if e.tag in ("system-out", "system-err"))
    lines = [l for l in text.splitlines() if l.startswith('eager pipelines, ')]
    parsed = [LINE.search(l) for l in lines]
    for l, m in zip(lines, parsed):
        if not m:
            fails.append(f'unparsed: {l[:160]}')
        elif m.group(5) != '0' or m.group(8) != '0':
            fails.append(f'pipelines created in decode: {l[:200]}')
        else:
            print(f'  {m.group(1)}: {m.group(2)} at open, {m.group(3)} in the prompt, 0 in {m.group(6)} single-row steps, '
                  f'0 in {m.group(9)} appends')
    if len(lines) != expect:
        fails.append(f'{len(lines)} case lines, not {expect}')
    for f in fails:
        print(f'failed: {f}')
    print(f'EAGER PASS ({len(lines)} cases, 0 pipelines in decode)' if not fails else f'EAGER FAIL: {len(fails)}')
    return 0 if not fails else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print(f'failed: eager-judge.py error: {e!r}')
        print('EAGER FAIL: 1')
        sys.exit(1)
