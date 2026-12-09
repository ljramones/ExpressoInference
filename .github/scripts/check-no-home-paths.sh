#!/usr/bin/env bash
# Fail when a tracked text file contains a macOS home-directory path. Evidence and benchmark records write the home
# directory as ~; docs use ~ or $HOME (inside double-quoted commands).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# A home path, or its dash-encoded form in temporary-directory names (the second alternative).
if git grep -n -I -E '/U[s]ers/|-U[s]ers-'; then
    echo "Tracked files contain home-directory paths; write ~ (or \$HOME inside quoted commands) instead." >&2
    exit 1
fi
echo "No home-directory paths in tracked files."
