#!/bin/bash
# Final Magnitude smoke checks with the patched scratch harness (under the GPU lock; brief).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$(cd "$HERE/../.." && pwd)"
PH=$HOME/.cache/expresso-bench/magnitude-survey-patch/inference/target/release/magnitude-harness
CACHE=$HOME/.cache/expresso-bench/magnitude-kernels-smoke-patched
t() { echo "== $(date +%T) $*"; }

t "B1 level-count decode: Llama 3.0 8B, retrieve:2k, default configurations, SEISMIC_COUNT_SCHEDULE=1"
rm -rf "$HERE/mag-sched"
SEISMIC_COUNT_SCHEDULE=1 timeout 300 "$PH" time --artifacts "$P/inputs/artifacts-llama3-8b.json" --template "$P/inputs/retrieve-2k.01c9af934dfb82ce.json" \
  --output "$HERE/mag-sched/harness" --cache-dir "$CACHE" --device metal --concurrency 1 --warm 2 --steps 4 --prefill-samples 2 \
  --lookahead on --decode-modes plain --untimed --tuning-defaults --attribution-steps 2 > "$HERE/mag-sched.stdout.log" 2> "$HERE/mag-sched.stderr.log"
echo "exit=$?"
echo "schedule lines: $(grep -c 'seismic-schedule:' "$HERE/mag-sched.stderr.log") total"
awk '/magnitude-harness: decode context=/{d=1} d && /seismic-schedule:/' "$HERE/mag-sched.stderr.log" | sort | uniq -c | sort -rn | head -8
cp "$HERE/mag-sched.stderr.log" "$HERE/mag-sched/schedule.log"
python3 -I "$P/anchor_lib.py" attribution "$HERE/mag-sched/harness/result.json" | head -3

t "B2 cold survey: attention_output, Qwen3.5-9B tools:1k, 3 samples, SEISMIC_METAL_LLC_BYTES=64 MiB (compare smoke/kernels/mag-survey: 21.0 / 21.2 us default)"
rm -rf "$HERE/mag-survey-cold"
SEISMIC_METAL_LLC_BYTES=67108864 timeout 600 "$PH" prepare --artifacts "$P/inputs/artifacts.json" --template "$P/inputs/tools-1k.e48671abe5e34dc7.json" \
  --output "$HERE/mag-survey-cold" --cache-dir "$CACHE-survey-cold" --device metal --fresh-tuning --tuning-budget 1 \
  --tuning-survey "$HERE/mag-survey-cold/survey" --tuning-survey-entries attention_output --tuning-survey-samples 3 \
  > "$HERE/mag-survey-cold.stdout.log" 2> "$HERE/mag-survey-cold.stderr.log"
echo "exit=$?"
grep -o 'cold passes [0-9]* bytes' "$HERE/mag-survey-cold.stderr.log" "$HERE/mag-survey-cold"/*.jsonl 2>/dev/null | sort -u | head -3
python3 -I "$P/anchor_lib.py" survey "$HERE/mag-survey-cold/survey" | grep ' m1 '
t done
