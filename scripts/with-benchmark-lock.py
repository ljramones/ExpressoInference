#!/usr/bin/env python3
# Copied from DynamisGPU scripts/ (Apache-2.0, same author) so engine benchmarks share the M4 Max GPU lock.
"""Run a foreground benchmark controller under the same advisory lock as Step 5."""
import argparse
import os
import sys
from benchmark_lock import benchmark_lock, INHERITED_FD


def main():
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s -- COMMAND [ARG ...]")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("provide a foreground command")

    with benchmark_lock() as fd:
        # exec preserves the controller PID and signal handling. Its open file
        # description owns the lock until the controller exits or closes it.
        os.set_inheritable(fd, True)
        os.environ[INHERITED_FD] = str(fd)
        try:
            os.execvp(command[0], command)
        except FileNotFoundError:
            print(f"Command not found: {command[0]}", file=sys.stderr)
            return 127
        except OSError as exc:
            print(f"Could not launch {command[0]}: {exc}", file=sys.stderr)
            return 126


if __name__ == "__main__":
    sys.exit(main())
