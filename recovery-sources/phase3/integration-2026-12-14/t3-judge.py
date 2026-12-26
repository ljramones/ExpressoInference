"""T3 (PipelinedSamplerStressTest) judged per run on its intended case (Phase 3 integration, 2026-12-14). The class has two
cases, one per JVM: the recording run (hook on, 5 repeats; the fresh case skips without expresso.samplerStress.fresh) and
the fresh-JVM replay (the recording case skips with it). ei-suite.sh's --classes rule (no skip in the class) can't hold for
either run, so each run is judged here instead, fail closed: exactly one report, 2 tests, 0 failures and errors, the
intended case present and neither failed, errored nor skipped, and its VERDICT line in the output with the ring's skipped > 0.
Usage: t3-judge.py T3_REPORTS T3_FRESH_REPORTS"""
import glob, re, sys
from xml.etree import ElementTree as ET
runs = {sys.argv[1]: ('pipelinedDecodeThroughTheRetirementWindowEqualsUnpipelinedEveryRepeat',
                      r'T3 VERDICT: 4 cases x \(1 \+ 5\) runs and their stop runs bit-identical; ring RingStats\[.*skipped=([0-9]+)\]'),
        sys.argv[2]: ('aFreshJvmsPipelinedRunsEqualTheRecordedOnes',
                      r'T3 FRESH VERDICT: 4 cases equal the recorded digests; ring RingStats\[.*skipped=([0-9]+)\]')}
bad = 0
for d, (case, pat) in runs.items():
    try:
        fs = glob.glob(d + '/TEST-*PipelinedSamplerStressTest.xml')
        if len(fs) != 1: raise ValueError(f'{len(fs)} reports in {d}')
        r = ET.parse(fs[0]).getroot()
        text = "\n".join((e.text or "") for e in r.iter() if e.tag in ("system-out", "system-err"))
        cs = [c for c in r.iter('testcase') if c.get('name') == case]
        m = re.search(pat, text)
        ok = (len(cs) == 1 and all(cs[0].find(t) is None for t in ('failure', 'error', 'skipped')) and r.get('failures') == '0'
              and r.get('errors') == '0' and r.get('tests') == '2' and m is not None and int(m.group(1)) > 0)
        print(f"{d}: tests {r.get('tests')}, failures {r.get('failures')}, errors {r.get('errors')}, skipped {r.get('skipped')}; "
              f"{case}: {'ran and passed' if ok else 'NOT PASSED'}; {m.group(0) if m else 'verdict line MISSING'}")
    except Exception as e:
        print(f'failed: {d}: {e!r}'); ok = False
    bad += not ok
print('T3 JUDGE PASS' if not bad else f'T3 JUDGE FAIL: {bad}')
sys.exit(1 if bad else 0)
