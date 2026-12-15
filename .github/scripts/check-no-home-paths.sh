#!/usr/bin/env bash
# Fail when a tracked text file contains a macOS home-directory path. Evidence and benchmark records write the home
# directory as ~; docs use ~ or $HOME (inside double-quoted commands).
set -euo pipefail
# A failed rev-parse stops here (set -e on the assignment); `cd "$(...)"` would have stayed in the current directory.
top=$(git rev-parse --show-toplevel)
cd "$top"
# A home path, or its dash-encoded form in temporary-directory names (the second alternative).
# git grep: 0 = a match (fail), 1 = no match (pass), anything else is an error and fails too (guards fail closed).
status=0
git grep -n -I -E '/U[s]ers/|-U[s]ers-' || status=$?
if [ "$status" -eq 0 ]; then
    echo "Tracked files contain home-directory paths; write ~ (or \$HOME inside quoted commands) instead." >&2
    exit 1
elif [ "$status" -ne 1 ]; then
    echo "git grep failed (exit $status): the home-path check did not run." >&2
    exit 2
fi
echo "No home-directory paths in tracked files."
