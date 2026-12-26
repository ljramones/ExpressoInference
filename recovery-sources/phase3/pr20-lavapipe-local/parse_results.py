"""Judge the local lavapipe validation run from its test output, and write summary.txt.

Usage: python3 -I parse_results.py <pr20-lavapipe-local dir> <CI log of the cancelled run>

PASS needs all of these; anything missing or unparsed is a FAIL:
  * three mvn invocations by gpu-conformance.sh (primitive run, compact attention, staged attention), each with
    parsed surefire XML, and no failure or error in any of them;
  * the primitive run reports the CPU and GPU modules, one result per *Test.java in the f70f44e tree (81: main's 80
    plus SamplerRetirementTest, which PR #20 adds), and every class CI started is among them;
  * the two attention runs each report VulkanAttentionTest with tests > 0;
  * check_fixed_conformance.py and check_primitive_reports.py printed their success lines;
  * no line of the log or of any surefire report matches validate-gpu-run.py's validation-message pattern;
  * the conformance step and the container exit with status 0 (a consistency check, not the judgment).
"""
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

# Same pattern as DynamisGPU@82ad84d scripts/validate-gpu-run.py
VALIDATION = re.compile(r"Validation Error:|\bVUID-[\w-]+|SYNC-HAZARD-|Shader Validation Error|"
                        r"Invalid device (?:load|store)|MTLCommandBufferErrorDomain", re.IGNORECASE)
import subprocess
CI_PRIOR_QUANTIZED = "VulkanQuantizedTest on CI: 229.4 s (slow run), 121 s and 87 s (the two runs before)"

here = Path(sys.argv[1])
ci_log = Path(sys.argv[2])
out = here / "out"
problems = []
lines = []


def say(text=""):
    lines.append(text)


def read(path):
    try:
        return path.read_text(errors="replace")
    except OSError:
        return None


def suites(directory):
    result = {}
    for path in sorted(directory.glob("*/TEST-*.xml")):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as error:
            problems.append(f"unparsed XML {path.name}: {error}")
            continue
        name = root.attrib.get("name", path.stem[5:])
        result[name] = {
            "module": path.parent.name,
            "tests": int(root.attrib.get("tests", 0)),
            "failures": int(root.attrib.get("failures", 0)),
            "errors": int(root.attrib.get("errors", 0)),
            "skipped": int(root.attrib.get("skipped", 0)),
            "time": float(root.attrib.get("time", 0) or 0),
            "failed_cases": [c.attrib.get("name") for c in root.iter("testcase")
                             if c.find("failure") is not None or c.find("error") is not None],
        }
    return result


def totals(found):
    return {k: sum(s[k] for s in found.values()) for k in ("tests", "failures", "errors", "skipped")}


# CI's per-class times from the cancelled run's log
ci_times = {}
ci_text = read(ci_log) or ""
for match in re.finditer(r"Time elapsed: ([\d.]+) s -- in org\.dynamisengine\.[\w.]+\.(\w+)", ci_text):
    ci_times[match.group(2)] = float(match.group(1))

log = read(out / "full.log")
if log is None:
    problems.append("full.log missing")
    log = ""

# mvn invocations
index = read(out / "mvn-invocations" / "index.tsv")
invocations = []
if index is None:
    problems.append("mvn-invocations/index.tsv missing")
else:
    for row in index.splitlines():
        n, start, end, status, _real, args = row.split("\t", 5)
        invocations.append({"n": n, "seconds": float(end) - float(start), "status": int(status), "args": args,
                            "suites": suites(out / "mvn-invocations" / n)})
if len(invocations) != 3:
    problems.append(f"expected 3 mvn invocations, found {len(invocations)}")

say("Local reproduction: DynamisMLKernels PR #20 (f70f44e), job 'hardware / Vulkan conformance (lavapipe) — validation'")
say(f"Image: {(read(out / 'image.txt') or 'missing').strip()}")
say(f"JDK: {(read(out / 'java-version.txt') or 'missing').strip().splitlines()[0:2]}")
say("Packages: " + " | ".join((read(out / "package-versions.txt") or "missing").split("\n")).strip(" |"))
device = re.findall(r"(deviceName|driverInfo|apiVersion)\s*=\s*(.+)", log)
say("Device: " + "; ".join(sorted({f"{k} = {v.strip()}" for k, v in device})))
say()

for i, inv in enumerate(invocations):
    label = ["primitive run (cpu + gpu modules)", "VulkanAttentionTest compact", "VulkanAttentionTest staged"][i] \
        if i < 3 else f"extra invocation {inv['n']}"
    t = totals(inv["suites"])
    modules = sorted({s["module"] for s in inv["suites"].values()})
    say(f"mvn #{inv['n']} {label}: exit {inv['status']}, {inv['seconds']:.1f} s wall, {len(inv['suites'])} classes "
        f"({', '.join(modules) or 'none'}), tests {t['tests']}, failures {t['failures']}, errors {t['errors']}, "
        f"skipped {t['skipped']}")
    for name, s in inv["suites"].items():
        if s["failures"] or s["errors"]:
            problems.append(f"mvn #{inv['n']}: {name} failures {s['failures']} errors {s['errors']} "
                            f"{s['failed_cases']}")
    if inv["status"] != 0:
        problems.append(f"mvn #{inv['n']} exit status {inv['status']}")
    if not inv["suites"]:
        problems.append(f"mvn #{inv['n']} wrote no surefire XML")

if invocations:
    primary = invocations[0]["suites"]
    cpu = sum(1 for s in primary.values() if s["module"] == "dynamis-ml-kernels-cpu")
    gpu = sum(1 for s in primary.values() if s["module"] == "dynamis-ml-kernels-gpu")
    tree = subprocess.run(["git", "-C", str(here / "inputs/dmk.git"), "ls-tree", "-r", "--name-only", "pr20-head"],
                          capture_output=True, text=True)
    sources = {Path(f).stem for f in tree.stdout.splitlines() if "/src/test/" in f and f.endswith("Test.java")}
    if tree.returncode != 0 or not sources:
        problems.append("could not list the test classes of the f70f44e tree")
    ran = {name.rsplit(".", 1)[-1] for name in primary}
    ci_started = {m.group(1).rsplit(".", 1)[-1] for m in re.finditer(r"\[INFO\] Running (org\.dynamisengine\.[\w.]+)", ci_text)}
    ci_done = {m.group(1).rsplit(".", 1)[-1] for m in re.finditer(r"Tests run: .* -- in (org\.dynamisengine\.[\w.]+)", ci_text)}
    say(f"Primitive run classes: {len(primary)} (cpu {cpu}, gpu {gpu}); *Test.java in the f70f44e tree: {len(sources)}; "
        f"CI (cancelled) completed {len(ci_done)}, started {len(ci_started)}")
    say(f"  Classes CI did not finish, run here: {', '.join(sorted(ran - ci_done)) or 'none'}")
    if cpu == 0 or gpu == 0:
        problems.append("primitive run is missing a module's reports")
    if ran != sources:
        problems.append(f"classes run differ from the tree's test classes: missing {sorted(sources - ran)}, "
                        f"extra {sorted(ran - sources)}")
    if not ci_started or ci_started - ran:
        problems.append(f"classes CI started that did not run here: {sorted(ci_started - ran)}")
for inv in invocations[1:3]:
    att = [s for n, s in inv["suites"].items() if n.endswith(".VulkanAttentionTest")]
    if not att or att[0]["tests"] == 0:
        problems.append(f"mvn #{inv['n']} has no VulkanAttentionTest result")

grand = {k: sum(totals(inv["suites"])[k] for inv in invocations) for k in ("tests", "failures", "errors", "skipped")}
say(f"All invocations: tests {grand['tests']}, failures {grand['failures']}, errors {grand['errors']}, "
    f"skipped {grand['skipped']}")

# The report checkers' success lines
fixed_ok = re.search(r"^.*lavapipe: 3ae211f .* total, \d+ passed, \d+ skipped$", log, re.MULTILINE)
prim_ok = re.search(r"^.*lavapipe validation: (\d+) passed, (\d+) total primitive cases; pre-move (\d+)/247$", log,
                    re.MULTILINE)
say("check_fixed_conformance.py: " + (fixed_ok.group(0).split(" ", 1)[-1] if fixed_ok else "NO SUCCESS LINE"))
say("check_primitive_reports.py: " + (prim_ok.group(0).split(" ", 1)[-1] if prim_ok else "NO SUCCESS LINE"))
if not fixed_ok:
    problems.append("check_fixed_conformance.py success line missing")
if not prim_ok:
    problems.append("check_primitive_reports.py success line missing")
if re.search(r"The primitive conformance run lost coverage|lavapipe: missing ", log):
    problems.append("a report checker reported lost coverage")

# Validation messages: the log and every surefire file
findings = [line.strip() for line in log.splitlines() if VALIDATION.search(line)]
for path in (out / "mvn-invocations").rglob("*"):
    if path.is_file() and path.suffix in {".xml", ".txt", ".dumpstream"}:
        findings += [f"{path.name}: {line.strip()}" for line in (read(path) or "").splitlines()
                     if VALIDATION.search(line)]
say(f"Validation messages (validate-gpu-run.py pattern): {len(findings)}")
for finding in findings[:20]:
    say(f"  {finding[:300]}")
if findings:
    problems.append(f"{len(findings)} validation message(s)")

# Step durations, local and CI
say()
say("Step durations (local, aarch64 container, 4 CPUs):")
timings = read(out / "step-timings.tsv")
step_status = {}
if timings is None:
    problems.append("step-timings.tsv missing")
else:
    for row in timings.splitlines()[1:]:
        name, _s, _e, seconds, status = row.split("\t")
        step_status[name] = int(status)
        say(f"  {name}: {seconds} s, exit {status}")
conformance = step_status.get("Run caller conformance on lavapipe")
if conformance is None:
    problems.append("conformance step did not run")
elif conformance != 0:
    problems.append(f"conformance step exit status {conformance}")
container = (read(out / "container-exit-status.txt") or "missing").strip()
wall = (read(out / "container-wall-seconds.txt") or "missing").strip()
say(f"  container total (prep + steps): {wall} s, exit {container}")
if container != "0":
    problems.append(f"container exit status {container}")

ci_steps = []
for match in re.finditer(r"^﻿?(\S+)Z ##\[group\]Run (.*)$", ci_text, re.MULTILINE):
    ci_steps.append((match.group(1), match.group(2)))
end = re.search(r"^(\S+)Z ##\[error\]The operation was canceled", ci_text, re.MULTILINE)
if ci_steps:
    from datetime import datetime

    def stamp(text):
        return datetime.fromisoformat(text[:26])

    say("Step durations (CI, slow cancelled run, x86_64):")
    marks = ci_steps + ([(end.group(1), "(cancelled)")] if end else [])
    for (t0, name), (t1, _) in zip(marks, marks[1:]):
        say(f"  {name[:70]}: {(stamp(t1) - stamp(t0)).total_seconds():.1f} s")

# Vulkan suites and other slow classes, local against CI
say()
say("Per-class wall time, primitive run (local s / CI slow-run s), Vulkan suites and classes over 5 s:")
if invocations:
    for name, s in sorted(invocations[0]["suites"].items(), key=lambda kv: -kv[1]["time"]):
        short = name.rsplit(".", 1)[-1]
        if short.startswith("Vulkan") or s["time"] > 5:
            ci = ci_times.get(short)
            say(f"  {short}: {s['time']:.1f} / {ci if ci is not None else 'not reached'}  "
                f"(tests {s['tests']}, skipped {s['skipped']}, failures {s['failures']}, errors {s['errors']})")
    for inv in invocations[1:3]:
        for name, s in inv["suites"].items():
            if name.endswith("VulkanAttentionTest"):
                say(f"  VulkanAttentionTest in mvn #{inv['n']}: {s['time']:.1f} s (tests {s['tests']}, "
                    f"skipped {s['skipped']})")
say(f"  ({CI_PRIOR_QUANTIZED})")

say()
if problems:
    say("Problems:")
    for problem in problems:
        say(f"  {problem}")
    verdict = "LOCAL LAVAPIPE VALIDATION FAIL: " + "; ".join(problems)[:500]
else:
    verdict = "LOCAL LAVAPIPE VALIDATION PASS"
say(verdict)
(here / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
