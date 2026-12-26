#!/usr/bin/env python3
"""Flag shell lines that read $? after a command substitution in the same command (exit-status audit, 2026-12-12).

In bash, zsh and sh, `cmd; echo "$(date) exit $?"` prints the status of `date`, not of `cmd`: the substitution runs
first and sets $?. Capture the status before anything else runs: `cmd; rc=$?; echo "$(date) exit $rc"`.
Usage: check_exit_status.py FILE_OR_DIR...   Exit 1 if any line is flagged.
"""
import re
import sys
from pathlib import Path

SPLIT = re.compile(r";|&&|\|\|")
flagged = scanned = 0
if not sys.argv[1:]:
    sys.exit("usage: check_exit_status.py FILE_OR_DIR...")
for arg in sys.argv[1:]:
    p = Path(arg)
    files = sorted(f for f in p.rglob("*.sh") if not any(part.startswith("m2") or part in ("target", ".git") for part in f.parts)) if p.is_dir() else [p]
    for f in files:
        scanned += 1
        for n, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for command in SPLIT.split(line):
                i = command.find("$?")
                if i > 0 and ("$(" in command[:i] or "`" in command[:i]):
                    print(f"{f}:{n}: {line.strip()[:160]}")
                    flagged += 1
                    break
print(f"check_exit_status: {flagged} line(s) read $? after a command substitution ({scanned} file(s) scanned)")
# nothing scanned is not a pass (guards fail closed, 2026-12-14)
sys.exit(1 if flagged or not scanned else 0)
