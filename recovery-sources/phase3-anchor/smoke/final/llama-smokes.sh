#!/bin/bash
# Final llama.cpp smoke checks (under the GPU lock; brief; not measurements).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$(cd "$HERE/../.." && pwd)"
L3=$HOME/.cache/expresso-bench/models/bartowski--Meta-Llama-3-8B-Instruct-GGUF@4ebc4aa83d60a5d6f9e1e1e9272a4d6306d770c1/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
LB=$HOME/.cache/expresso-oracle/llama.cpp-1579b0254527/src/build/bin/llama-bench
CB=$HOME/.cache/expresso-bench/llama.cpp-1579b0254527-counters/build/bin/llama-bench
TBR=$P/kernels/tbo-rotate/test-backend-ops-rotate
t() { echo "== $(date +%T) $*"; }

t "1 stock llama-bench on Llama 3.0 8B: load + 8 tokens at depth 128"
"$LB" -m "$L3" -p 0 -n 8 -d 128 -r 1 -fa on -o json > "$HERE/llama3-bench.json" 2> "$HERE/llama3-bench.log"; echo "exit=$?"
python3 -I -c "import json,sys; t=json.load(open(sys.argv[1]))[0]; print(t['model_type'], t['n_gen'], 'tokens', t['n_depth'], 'depth', round(t['avg_ts'],1), 'tok/s', t['type_k'], t['flash_attn'])" "$HERE/llama3-bench.json"

t "5 stock GGML_METAL_GRAPH_DEBUG on Llama 3.0 8B (4 tokens, depth 0)"
GGML_METAL_GRAPH_DEBUG=1 "$LB" -m "$L3" -p 0 -n 4 -d 0 -r 1 --no-warmup -fa on -o json -v > "$HERE/dispatch-llama3-stock.json" 2> "$HERE/dispatch-llama3-stock.log"; echo "exit=$?"
python3 -I "$P/anchor_lib.py" dispatches "$HERE/dispatch-llama3-stock.log" 4 | cut -c1-300

t "A counter build: GGML_METAL_COUNT=1 + GRAPH_DEBUG on Llama 3.0 8B (4 tokens, depth 0)"
GGML_METAL_GRAPH_DEBUG=1 GGML_METAL_COUNT=1 "$CB" -m "$L3" -p 0 -n 4 -d 0 -r 1 --no-warmup -fa on -o json -v > "$HERE/dispatch-llama3-count.json" 2> "$HERE/dispatch-llama3-count.log"; echo "exit=$?"
grep 'ggml-metal-count:' "$HERE/dispatch-llama3-count.log"
python3 -I "$P/anchor_lib.py" dispatches "$HERE/dispatch-llama3-count.log" 4 | cut -c1-300
t "A counter build at depth 4096 (FA reduce passes appear with history): 2 tokens"
GGML_METAL_COUNT=1 "$CB" -m "$L3" -p 0 -n 2 -d 4096 -r 1 --no-warmup -fa on -o json -v > /dev/null 2> "$HERE/dispatch-llama3-count-4k.log"; echo "exit=$?"
grep 'ggml-metal-count:' "$HERE/dispatch-llama3-count-4k.log" | tail -3

t "3 r4 GEMV step (4 copies per shape)"
for s in "4096 4096 9437184" "14336 4096 33030144" "4096 14336 33030144"; do
  set -- $s
  TBO_ROTATE_BYTES=$(( 4 * $3 )) GGML_METAL_CONCURRENCY_DISABLE=1 "$TBR" perf -b MTL0 -o MUL_MAT \
    -p "^type_a=q4_K,type_b=f32,m=$1,n=1,k=$2,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1," > "$HERE/r4-$1x$2.txt" 2> "$HERE/r4-$1x$2.log"
  echo "exit=$? $(grep -o 'tbo-rotate: .*' "$HERE/r4-$1x$2.log" | sed 's/MUL_MAT type_a.*src_overlap[^:]*: //' | sort -u)"
  python3 -I "$P/anchor_lib.py" tbo "$HERE/r4-$1x$2.txt" | cut -c1-110
done
t done
