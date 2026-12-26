#!/bin/bash
# Power-state sidecar for timing campaigns (Larry, 2026-12-12): every INTERVAL seconds, one line with
# whether a system-sleep-preventing wake assertion is held (and by whom), the power mode (low/high), AC power and
# thermal limits. Display sleep/wake comes from `pmset -g log` after the run (polling it costs ~4.6 s of CPU).
# Tests the hypothesis that the 32K two-state flip is a power-state effect; summaries join it to runs by timestamp.
# Usage: power-state-logger.sh OUT_FILE [INTERVAL] [PID_TO_FOLLOW]   (exits when PID_TO_FOLLOW ends, if given)
out=${1:?output file}; interval=${2:-20}; follow=${3:-}
echo "# time wake_assertion holders powermode(0 auto,1 low,2 high) ac thermal; display on/off: pmset -g log afterwards (too costly to poll)" >> "$out"
while :; do
  if [ -n "$follow" ] && ! kill -0 "$follow" 2>/dev/null; then break; fi
  t=$(date +%H:%M:%S)
  a=$(pmset -g assertions 2>/dev/null)
  held=$(echo "$a" | awk '/^ *PreventUserIdleSystemSleep +[0-9]/ {print $2; exit}')
  who=$(echo "$a" | grep -E 'PreventUserIdleSystemSleep named' | sed -E 's/.*\(([^)]*)\).*/\1/' | awk '{print $1}' | sort -u | tr '\n' ',' | sed 's/,$//')
  pm=$(pmset -g | awk '$1 == "powermode" || $1 == "lowpowermode" {print $1 "=" $2; exit}')
  ac=$(pmset -g batt | head -1 | grep -q "AC Power" && echo AC || echo battery)
  th=$(pmset -g therm 2>/dev/null | awk -F'= ' '/CPU_Speed_Limit|Scheduler_Limit/ {printf "%s%s", sep, $2; sep="/"}')
  echo "$t wake_assertion=${held:-?} holders=${who:-none} ${pm:-powermode=?} power=$ac thermal=${th:-none}" >> "$out"
  sleep "$interval"
done
