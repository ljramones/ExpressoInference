#!/bin/bash
# Builds gemv_bench twice from one source: against the W3 fork's ggml (static libs, build-anchor)
# and stock b12977's ggml (shared libs, build-w3). Neither llama.cpp tree is rebuilt or modified.
# CPU-only; no GPU use. Output: build/fork/gemv_bench, build/stock/gemv_bench, build/*.log
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SCRATCH=/private/tmp/claude-501/-Users-larrymitchell-Dynamis-AI-extra/9d7f0985-0e55-4840-9d3c-6d26d2a6b886/scratchpad
FORK="${FORK_TREE:-$SCRATCH/llama-anchor/src}"
STOCK="${STOCK_TREE:-$SCRATCH/llama-stock/src}"
FORK_BUILD="$FORK/build-anchor"
STOCK_BUILD="$STOCK/build-w3"

for f in "$FORK_BUILD/ggml/src/libggml.a" "$FORK_BUILD/ggml/src/libggml-base.a" "$FORK_BUILD/ggml/src/libggml-cpu.a" \
         "$FORK_BUILD/ggml/src/ggml-metal/libggml-metal.a" "$FORK_BUILD/ggml/src/ggml-blas/libggml-blas.a" \
         "$STOCK_BUILD/bin/libggml.dylib" "$STOCK_BUILD/bin/libggml-base.dylib" "$STOCK_BUILD/bin/libggml-cpu.dylib" \
         "$STOCK_BUILD/bin/libggml-metal.dylib" "$STOCK_BUILD/bin/libggml-blas.dylib"; do
    [ -f "$f" ] || { echo "build.sh: missing $f" >&2; exit 2; }
done

CXXFLAGS="-std=c++17 -O2 -Wall -Wno-unused-function"
mkdir -p "$HERE/build/fork" "$HERE/build/stock"

# fork: the same static link line CMake used for test-backend-ops in build-anchor (build.ninja LINK_LIBRARIES)
(
  set -x
  c++ $CXXFLAGS -DGEMV_BUILD_LABEL='"fork"' -I"$FORK/ggml/include" "$HERE/gemv_bench.cpp" \
      -Wl,-search_paths_first \
      "$FORK_BUILD/ggml/src/libggml.a" "$FORK_BUILD/ggml/src/libggml-cpu.a" "$FORK_BUILD/ggml/src/ggml-blas/libggml-blas.a" \
      -framework Accelerate "$FORK_BUILD/ggml/src/ggml-metal/libggml-metal.a" "$FORK_BUILD/ggml/src/libggml-base.a" \
      -lm -framework Foundation -framework Metal -framework MetalKit \
      -o "$HERE/build/fork/gemv_bench"
) > "$HERE/build/fork.log" 2>&1 || { cat "$HERE/build/fork.log" >&2; exit 1; }

# stock: shared libs, rpath to build-w3/bin (as CMake linked test-backend-ops there)
(
  set -x
  c++ $CXXFLAGS -DGEMV_BUILD_LABEL='"stock"' -I"$STOCK/ggml/include" "$HERE/gemv_bench.cpp" \
      -Wl,-rpath,"$STOCK_BUILD/bin" \
      "$STOCK_BUILD/bin/libggml.dylib" "$STOCK_BUILD/bin/libggml-cpu.dylib" "$STOCK_BUILD/bin/libggml-blas.dylib" \
      "$STOCK_BUILD/bin/libggml-metal.dylib" "$STOCK_BUILD/bin/libggml-base.dylib" \
      -o "$HERE/build/stock/gemv_bench"
) > "$HERE/build/stock.log" 2>&1 || { cat "$HERE/build/stock.log" >&2; exit 1; }

# the stock binary must resolve every ggml dylib from build-w3/bin, never the fork or a system copy
otool -L "$HERE/build/stock/gemv_bench" > "$HERE/build/stock-otool.txt"
if otool -L "$HERE/build/fork/gemv_bench" | grep -q libggml; then
    echo "build.sh: fork binary links a ggml dylib (expected static)" >&2; exit 1
fi
echo "built: $HERE/build/fork/gemv_bench $HERE/build/stock/gemv_bench"
