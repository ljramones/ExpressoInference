"""Fail-closed judge of one part of the Phase 3 shape-case run (written 2026-12-14), from its surefire XML reports.

Every check that can't be evaluated is a failure: a missing directory, no reports, an unparsable report, an expected
class or test without a report, a test skipped, a printed report missing or not matching. Checks:
  - every TEST-*.xml parses, and no test case in any of them failed or errored;
  - each expected class has a report with tests > 0 and no failure or error: {prefix}QuantizedTest, {prefix}InferenceTest
    and {prefix}RopeKvTest, and with --routing FastRouteRefusalTest and RopeKvRoutingTest (no skips there either);
  - each test the shape cases changed ran (present, not skipped) and passed: skinny1EqualsTheGenericSkinny,
    foldEqualsTheSeparateDispatches, fallbackEqualsTheSeparateDispatches, fastRmsNormEqualsThePortableKernel and
    fastExactRmsNormEqualsItsTwin;
  - their printed reports (each test case's system-out) carry the shape cases on the part's backend:
      SKINNY1-EQUALITY: 48 cases (31 on the one-row entry, 17 fallbacks), 49 and 32 with --heavy; every 1B / 3B / 70B
        case listed with its shape and path; the heavy case (the 70B head) listed exactly when --heavy, and the heavy
        line saying so; every case compared or path-checked in all 8 configurations, at most the 4 off-16-byte cases
        path only;
      ROPEKV-FOLD: 12 cases, at least 4 instances folding each (48 folded configurations), 7 positions each;
      ROPEKV-FALLBACK: 160 comparisons (5 head geometries);
      NORM-FAST-EQUALITY: 16 shapes, 128 comparisons, widths 2048, 3072 and 8192 among them, 16 past FAST_MAX_N;
      NORM-TWIN: the widths 4096, 2048, 3072 and 8192.
Prints each check, each failure, and a last line "JUDGE PASS" or "JUDGE FAIL: n"; exits 0 only on PASS.

Usage: shapes-judge.py --reports DIR --prefix Metal|Vulkan --backend METAL|VULKAN [--heavy] [--routing]
"""
import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

# name -> (format and shape as the test prints them, the path the case expects)
ONE_ROW = [
    ("1B q / o + residual", "Q4K 1x2048x2048 batch 1", "SKINNY1"),
    ("1B stacked q|k|v", "Q4K 1x3072x2048 batch 1", "SKINNY1"),
    ("1B k / v Q6_K", "Q6K 1x512x2048 batch 1", "SKINNY1"),
    ("1B up", "Q4K 1x8192x2048 batch 1", "SKINNY1"),
    ("1B down Q6_K + residual", "Q6K 1x2048x8192 batch 1", "SKINNY1"),
    ("1B head", "Q6K 1x128256x2048 batch 1", "SKINNY1"),
    ("3B q / o + residual", "Q4K 1x3072x3072 batch 1", "SKINNY1"),
    ("3B stacked q|k|v", "Q4K 1x5120x3072 batch 1", "SKINNY1"),
    ("3B k / v Q6_K", "Q6K 1x1024x3072 batch 1", "SKINNY1"),
    ("3B up", "Q4K 1x8192x3072 batch 1", "SKINNY1"),
    ("3B down Q4_K + residual", "Q4K 1x3072x8192 batch 1", "SKINNY1"),
    ("3B head", "Q6K 1x128256x3072 batch 1", "SKINNY1"),
    ("70B q / o + residual", "Q4K 1x8192x8192 batch 1", "SKINNY1"),
    ("70B stacked q|k|v", "Q4K 1x10240x8192 batch 1", "SKINNY1"),
    ("70B k / v Q6_K", "Q6K 1x1024x8192 batch 1", "SKINNY1"),
    ("70B up", "Q4K 1x28672x8192 batch 1", "SKINNY1"),
    ("70B down Q4_K + residual", "Q4K 1x8192x28672 batch 1", "SKINNY1"),
    ("70B down Q6_K + residual", "Q6K 1x8192x28672 batch 1", "SKINNY1"),
    ("1B q / o, two rows", "Q4K 2x2048x2048 batch 1", "SKINNY"),
    ("3B down Q6_K, a batch of two", "Q6K 1x3072x8192 batch 2", "SKINNY"),
    ("70B q / o + residual, two rows", "Q4K 2x8192x8192 batch 1", "SKINNY"),
]
HEAVY = ("70B head (heavy)", "Q6K 1x128256x8192 batch 1", "SKINNY1")
# the suite's cases before the shape cases: 27, 13 on the entry, 4 of the fallbacks off 16 bytes (possibly path only)
BEFORE, BEFORE_TAKEN, OFF16 = 27, 13, 4
FOLD_CASES, POSITIONS, PORTABLE_INSTANCES = 12, 7, 4
FALLBACK_COMPARISONS = 5 * 32
NORM_SHAPES, NORM_PAST = 16, 16

SKINNY1 = re.compile(r"^SKINNY1-EQUALITY (.+) \((\w+)\): (\d+) cases \((\d+) on the one-row entry, (\d+) fallbacks\) x geometry"
                     r" 64/256 x FP16/FP32 C x default/fast exact: (\d+) byte-for-byte comparisons with the generic SKINNY,"
                     r" all equal; (\d+) also equal to the CPU twin; (\d+) path checks only", re.M)
FOLD = re.compile(r"^ROPEKV-FOLD (.+) \((\w+)\): (\d+) instances x (\d+) cases: (\d+) folded configurations \((\d+) with the"
                  r" packed K/V fold\), (\d+) x (\d+) positions = (\d+) byte-for-byte comparisons", re.M)
FALLBACK = re.compile(r"^ROPEKV-FALLBACK (.+) \((\w+)\): (\d+) byte-for-byte comparisons", re.M)
NORM = re.compile(r"^NORM-FAST-EQUALITY (.+) \((\w+)\): (\d+) shapes x .* = (\d+) byte-for-byte comparisons with norm_\*,"
                  r" all equal; widths \[([0-9, ]+)\]; (\d+) past Norms\.FAST_MAX_N", re.M)
TWIN = re.compile(r"^NORM-TWIN (.+) \((\w+)\): fast exact RMSNorm equals its CPU twin bit for bit at widths 4096, 2048,"
                  r" 3072 and 8192, 1 and 16 rows", re.M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--prefix", required=True, choices=["Metal", "Vulkan"])
    ap.add_argument("--backend", required=True, choices=["METAL", "VULKAN"])
    ap.add_argument("--heavy", action="store_true")
    ap.add_argument("--routing", action="store_true")
    a = ap.parse_args()
    failures = []

    def fail(msg):
        failures.append(msg)

    d = Path(a.reports)
    suites, cases = {}, {}
    if not d.is_dir():
        fail(f"reports directory missing: {d}")
    else:
        files = sorted(d.glob("TEST-*.xml"))
        if not files:
            fail(f"no reports in {d}")
        for f in files:
            try:
                root = ET.parse(f).getroot()
                counts = {k: int(root.get(k)) for k in ("tests", "failures", "errors", "skipped")}
            except Exception as e:   # unparsable: a failure, never a pass
                fail(f"unparsable report {f.name}: {e}")
                continue
            suites[root.get("name", "").split(".")[-1]] = counts
            for tc in root.iter("testcase"):
                key = (tc.get("classname", "").split(".")[-1], tc.get("name", ""))
                state = "failed" if tc.find("failure") is not None else "errored" if tc.find("error") is not None \
                    else "skipped" if tc.find("skipped") is not None else "passed"
                out = "".join(e.text or "" for e in tc.findall("system-out"))
                if state in ("failed", "errored"):
                    fail(f"{key[0]}#{key[1]}: {state}")
                cases[key] = (state, out)

    classes = [a.prefix + c for c in ("QuantizedTest", "InferenceTest", "RopeKvTest")]
    if a.routing:
        classes += ["FastRouteRefusalTest", "RopeKvRoutingTest"]
    for c in classes:
        n = suites.get(c)
        if n is None:
            fail(f"{c}: no report")
            continue
        print(f"{c}: tests {n['tests']}, failures {n['failures']}, errors {n['errors']}, skipped {n['skipped']}")
        if n["tests"] <= 0 or n["failures"] or n["errors"]:
            fail(f"{c}: tests {n['tests']}, failures {n['failures']}, errors {n['errors']}")
        if c in ("FastRouteRefusalTest", "RopeKvRoutingTest") and n["skipped"]:
            fail(f"{c}: {n['skipped']} skipped")

    def output(cls, test):
        got = cases.get((a.prefix + cls, test))
        if got is None:
            fail(f"{a.prefix}{cls}#{test}: no report")
            return None
        state, out = got
        print(f"{a.prefix}{cls}#{test}: {state}")
        if state != "passed":
            fail(f"{a.prefix}{cls}#{test}: {state}, not passed")
            return None
        if not out.strip():
            fail(f"{a.prefix}{cls}#{test}: no printed report")
            return None
        return out

    def backend_ok(what, backend):
        if backend != a.backend:
            fail(f"{what}: backend {backend}, expected {a.backend}")

    # the one-row SKINNY entry
    out = output("QuantizedTest", "skinny1EqualsTheGenericSkinny")
    if out is not None:
        expected = ONE_ROW + ([HEAVY] if a.heavy else [])
        total = BEFORE + len(expected)
        taken = BEFORE_TAKEN + sum(1 for c in expected if c[2] == "SKINNY1")
        m = SKINNY1.search(out)
        if not m:
            fail("SKINNY1-EQUALITY: no summary line")
        else:
            dev, backend, n, t, fb, compared, twins, path_only = m.groups()
            n, t, fb, compared, twins, path_only = map(int, (n, t, fb, compared, twins, path_only))
            print(f"SKINNY1-EQUALITY {dev} ({backend}): {n} cases ({t} on the entry, {fb} fallbacks), {compared} compared,"
                  f" {twins} CPU twins, {path_only} path only")
            backend_ok("SKINNY1-EQUALITY", backend)
            if (n, t, fb) != (total, taken, total - taken):
                fail(f"SKINNY1-EQUALITY: {n} cases ({t} on the entry, {fb} fallbacks), expected {total} ({taken}, {total - taken})")
            if compared + path_only != 8 * total or path_only > 8 * OFF16:
                fail(f"SKINNY1-EQUALITY: {compared} compared + {path_only} path only, expected {8 * total} with at most"
                     f" {8 * OFF16} path only")
        heavy_line = [l for l in out.splitlines() if l.startswith("SKINNY1-EQUALITY heavy shapes: ")]
        want = "SKINNY1-EQUALITY heavy shapes: included" if a.heavy else "SKINNY1-EQUALITY heavy shapes: not run"
        if len(heavy_line) != 1 or not heavy_line[0].startswith(want):
            fail(f"SKINNY1-EQUALITY: heavy line {heavy_line!r}, expected one starting {want!r}")
        listed = {}
        for l in out.splitlines():
            if l.startswith("SKINNY1-EQUALITY case | "):
                f = l.split(" | ")
                if len(f) == 6:
                    listed[f[1]] = (f[2], f[5].strip())
        for name, shape, path in ONE_ROW + [HEAVY]:
            want_listed = (name, shape, path) != HEAVY or a.heavy
            got = listed.get(name)
            if not want_listed:
                if got is not None:
                    fail(f"SKINNY1-EQUALITY: the heavy case {name!r} ran without --heavy")
                continue
            if got != (shape, path):
                fail(f"SKINNY1-EQUALITY case {name!r}: listed as {got}, expected {(shape, path)}")
        print(f"SKINNY1-EQUALITY: {sum(1 for c in ONE_ROW + [HEAVY] if c[0] in listed)} shape cases listed")

    # the fold and its fallback
    out = output("RopeKvTest", "foldEqualsTheSeparateDispatches")
    if out is not None:
        m = FOLD.search(out)
        if not m:
            fail("ROPEKV-FOLD: no summary line")
        else:
            dev, backend, inst, n, folded, packed, folded2, pos, compared = m.groups()
            inst, n, folded, folded2, pos, compared = map(int, (inst, n, folded, folded2, pos, compared))
            print(f"ROPEKV-FOLD {dev} ({backend}): {inst} instances x {n} cases, {folded} folded, {compared} compared")
            backend_ok("ROPEKV-FOLD", backend)
            if n != FOLD_CASES:
                fail(f"ROPEKV-FOLD: {n} cases, expected {FOLD_CASES}")
            if folded < PORTABLE_INSTANCES * FOLD_CASES or folded2 != folded or pos != POSITIONS or compared != folded * POSITIONS:
                fail(f"ROPEKV-FOLD: {folded} folded ({folded2} x {pos} = {compared}), expected at least"
                     f" {PORTABLE_INSTANCES * FOLD_CASES}, x {POSITIONS} each")
    out = output("RopeKvTest", "fallbackEqualsTheSeparateDispatches")
    if out is not None:
        m = FALLBACK.search(out)
        if not m:
            fail("ROPEKV-FALLBACK: no summary line")
        else:
            print(f"ROPEKV-FALLBACK {m.group(1)} ({m.group(2)}): {m.group(3)} compared")
            backend_ok("ROPEKV-FALLBACK", m.group(2))
            if int(m.group(3)) != FALLBACK_COMPARISONS:
                fail(f"ROPEKV-FALLBACK: {m.group(3)} comparisons, expected {FALLBACK_COMPARISONS}")

    # the fast norm and the fast exact twin
    out = output("InferenceTest", "fastRmsNormEqualsThePortableKernel")
    if out is not None:
        m = NORM.search(out)
        if not m:
            fail("NORM-FAST-EQUALITY: no summary line")
        else:
            dev, backend, shapes, compared, widths, past = m.groups()
            widths = {int(w) for w in widths.split(",") if w.strip()}
            print(f"NORM-FAST-EQUALITY {dev} ({backend}): {shapes} shapes, {compared} compared, widths {sorted(widths)}, {past} past")
            backend_ok("NORM-FAST-EQUALITY", backend)
            if int(shapes) != NORM_SHAPES or int(compared) != 8 * NORM_SHAPES or int(past) != NORM_PAST \
                    or not {2048, 3072, 8192} <= widths:
                fail(f"NORM-FAST-EQUALITY: {shapes} shapes, {compared} compared, widths {sorted(widths)}, {past} past;"
                     f" expected {NORM_SHAPES}, {8 * NORM_SHAPES}, 2048, 3072 and 8192 among them, {NORM_PAST}")
    out = output("InferenceTest", "fastExactRmsNormEqualsItsTwin")
    if out is not None:
        m = TWIN.search(out)
        if not m:
            fail("NORM-TWIN: no summary line")
        else:
            print(f"NORM-TWIN {m.group(1)} ({m.group(2)}): widths 4096, 2048, 3072 and 8192")
            backend_ok("NORM-TWIN", m.group(2))

    for f in failures:
        print(f"failed: {f}")
    print("JUDGE PASS" if not failures else f"JUDGE FAIL: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:   # anything unexpected fails closed
        print(f"failed: shapes-judge.py error: {e}")
        print("JUDGE FAIL: 1")
        sys.exit(1)
