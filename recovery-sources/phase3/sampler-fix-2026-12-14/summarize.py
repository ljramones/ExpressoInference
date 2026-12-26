#!/usr/bin/env python3
"""Summarize the sampler-fix run from its surefire XML (not from exit lines): per step and test class, the totals and
each test case's status, then the lines the tests print about the ring (RingStats, skipped), the VERDICT lines and T3's
case lines. Usage: summarize.py OUT"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(sys.argv[1])
KEYS = ("sampler stress", "sampler ring", "T3 ", "VERDICT", "embedding gather", "pipelined generate")
bad = 0
for step in sorted(p for p in out.iterdir() if p.is_dir() and len(p.name) == 1):
    for xml in sorted(step.glob("TEST-*.xml")):
        root = ET.parse(xml).getroot()
        totals = {k: int(root.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
        name = xml.name[len("TEST-"):-len(".xml")].rsplit(".", 1)[-1]
        print(f"== {step.name} {name}: {totals}")
        for case in root.iter("testcase"):
            status = "PASS"
            for tag in ("failure", "error", "skipped"):
                e = case.find(tag)
                if e is not None:
                    status = f"{tag.upper()}: {(e.get('message') or '').strip()[:300]}"
                    if tag != "skipped":
                        bad += 1
            print(f"   {case.get('name')}: {status}")
        text = "\n".join((e.text or "") for e in root.iter() if e.tag in ("system-out", "system-err"))
        for line in text.splitlines():
            if any(k in line for k in KEYS):
                print(f"     | {line.strip()}")
print(f"TOTAL failing test cases across kept reports: {bad}")
