#!/bin/bash
# Brief smoke of the test-backend-ops perf steps exactly as run-anchor.sh runs them (console output),
# under the GPU lock. Not a measurement: one pass each, no cool-down.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$(dirname "$HERE")"
OUT="$HERE/kernels"
TB=$HOME/.cache/expresso-bench/llama.cpp-1579b0254527-tests/build/bin/test-backend-ops
TBR=$P/kernels/tbo-rotate/test-backend-ops-rotate
FILTER='^type_a=q4_K,type_b=f32,m=(4096|14336),n=1,k=(4096|14336),bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,'
echo "== $(date -u +%T) stock GEMV"
"$TB" perf -b MTL0 -o MUL_MAT -p "$FILTER" > "$OUT/tbo-gemv-stock-smoke.txt" 2> "$OUT/tbo-gemv-stock-smoke.log"; echo "exit=$?"
python3 -I "$P/anchor_lib.py" tbo "$OUT/tbo-gemv-stock-smoke.txt"
echo "== $(date -u +%T) rotated GEMV"
TBO_ROTATE_BYTES=268435456 GGML_METAL_CONCURRENCY_DISABLE=1 "$TBR" perf -b MTL0 -o MUL_MAT -p "$FILTER" > "$OUT/tbo-gemv-rotate-smoke.txt" 2> "$OUT/tbo-gemv-rotate-smoke.log"; echo "exit=$?"
grep tbo-rotate "$OUT/tbo-gemv-rotate-smoke.log" | sort -u | cut -c1-60,200-
python3 -I "$P/anchor_lib.py" tbo "$OUT/tbo-gemv-rotate-smoke.txt"
echo "== $(date -u +%T) Qwen3.5-9B decode MUL_MAT ops, rotated"
TBO_ROTATE_BYTES=268435456 GGML_METAL_CONCURRENCY_DISABLE=1 "$TBR" perf -b MTL0 -o MUL_MAT -p 'ne=\[[0-9]+,1,1,1\]' --test-file "$P/kernels/qwen35-9b-graph-ops.txt" > "$OUT/tbo-model-qwen-rotate-smoke.txt" 2> "$OUT/tbo-model-qwen-rotate-smoke.log"; echo "exit=$?"
python3 -I "$P/anchor_lib.py" tbo "$OUT/tbo-model-qwen-rotate-smoke.txt"
echo "== $(date -u +%T) done"
