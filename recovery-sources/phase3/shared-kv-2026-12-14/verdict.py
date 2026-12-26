"""Fail-closed verdict over a run's surefire XML reports and log (the maintainer, 2026-12-14 12:55: guards fail closed).

Every check that can't be evaluated is a failure: a missing directory, no reports, an unparsable report, an expected class
without a report, a report without tests. Prints each failure and a last line "VERDICT PASS" or "VERDICT FAIL: n"; exits 0
only on PASS.

Usage: verdict.py --reports DIR [DIR ...] [--classes A,B,...] [--all] [--log FILE] [--validation] [--threadgroup]
  --classes      each class (simple name) must have a report with tests > 0 and no failure, error or skip
  --all          every report in the directories: no failure or error (skips allowed and counted); total tests > 0
  --log FILE     the run's log, required non-empty for --validation and --threadgroup
  --validation   no Metal or Vulkan validation message in the log
  --threadgroup  the log carries MetalThreadgroupMemoryTest's report, and no C2.4 kernel (attn_decode_metal) is over the
                 limit or, under shader validation, not dispatchable
"""
import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

VALIDATION = re.compile(r"Validation Error:|\bVUID-[\w-]+|SYNC-HAZARD-|Shader Validation Error|"
                        r"Invalid device (?:load|store)|MTLCommandBufferErrorDomain", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True)
    ap.add_argument("--classes", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--validation", action="store_true")
    ap.add_argument("--threadgroup", action="store_true")
    a = ap.parse_args()
    failures = []
    suites = {}
    for d in a.reports:
        p = Path(d)
        if not p.is_dir():
            failures.append(f"reports directory missing: {d}")
            continue
        files = sorted(p.glob("TEST-*.xml"))
        if not files:
            failures.append(f"no reports in {d}")
        for f in files:
            try:
                r = ET.parse(f).getroot()
                name = r.get("name", "")
                counts = {k: int(r.get(k)) for k in ("tests", "failures", "errors", "skipped")}
            except Exception as e:   # unparsable: a failure, never a pass
                failures.append(f"unparsable report {f}: {e}")
                continue
            suites[name.split(".")[-1]] = (name, counts, str(f))
    for c in [x.strip() for x in a.classes.split(",") if x.strip()]:
        if c not in suites:
            failures.append(f"{c}: no report")
            continue
        n = suites[c][1]
        print(f"{c}: tests {n['tests']}, failures {n['failures']}, errors {n['errors']}, skipped {n['skipped']}")
        if n["tests"] <= 0 or n["failures"] or n["errors"] or n["skipped"]:
            failures.append(f"{c}: tests {n['tests']}, failures {n['failures']}, errors {n['errors']}, skipped {n['skipped']}")
    if a.all:
        total = {k: sum(s[1][k] for s in suites.values()) for k in ("tests", "failures", "errors", "skipped")}
        print(f"all reports: {len(suites)} classes; tests {total['tests']}, failures {total['failures']}, "
              f"errors {total['errors']}, skipped {total['skipped']}")
        if total["tests"] <= 0:
            failures.append("no tests ran")
        for c, (name, n, f) in sorted(suites.items()):
            if n["failures"] or n["errors"]:
                failures.append(f"{name}: failures {n['failures']}, errors {n['errors']}")
    if a.validation or a.threadgroup:
        if not a.log or not Path(a.log).is_file() or Path(a.log).stat().st_size == 0:
            failures.append(f"log missing or empty: {a.log}")
        else:
            text = Path(a.log).read_text(errors="replace")
            if a.validation:
                hits = [l.strip() for l in text.splitlines() if VALIDATION.search(l)]
                if hits:
                    failures.append(f"validation messages ({len(hits)}): {hits[0][:200]}")
            if a.threadgroup:
                lines = [l for l in text.splitlines() if "over the limit: " in l or "not dispatchable here: " in l]
                if not lines:
                    failures.append("no threadgroup-memory report in the log")
                elif "attn_decode_metal" in lines[-1]:
                    failures.append(f"a C2.4 kernel over the threadgroup limit: {lines[-1][:300]}")
                else:
                    print("threadgroup memory: no C2.4 kernel over the limit")
    for f in failures:
        print(f"failed: {f}")
    print("VERDICT PASS" if not failures else f"VERDICT FAIL: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:   # anything unexpected fails closed
        print(f"failed: verdict.py error: {e}")
        print("VERDICT FAIL: 1")
        sys.exit(1)
