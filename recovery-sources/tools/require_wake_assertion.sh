#!/bin/bash
# Exits non-zero unless a system-sleep-preventing wake assertion is held by a caffeinate process (Larry, 2026-12-12:
# required for every unattended run). Drivers call it before their first step, after re-executing under caffeinate -i -s.
a=$(pmset -g assertions)
held=$(echo "$a" | awk '/^ *PreventUserIdleSystemSleep +[0-9]/ {print $2; exit}')
if [ "$held" != "1" ] || ! echo "$a" | grep -E 'PreventUserIdleSystemSleep named' | grep -q caffeinate; then
  echo "require_wake_assertion: no caffeinate wake assertion is held (PreventUserIdleSystemSleep=$held); run under caffeinate -i -s" >&2
  exit 1
fi
echo "require_wake_assertion: held ($(echo "$a" | grep -E 'PreventUserIdleSystemSleep named' | grep -c caffeinate) caffeinate assertion(s))"
