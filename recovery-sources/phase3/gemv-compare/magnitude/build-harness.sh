#!/bin/bash
# Build the gemv-compare example (metal_gemv) in the scratch copy; prints its SHA-256.
set -euo pipefail
SCRATCH="${1:-$HOME/.cache/expresso-bench/magnitude-gemv-e103c75c2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
R="$HOME/.cache/expresso-bench/rust"
export RUSTUP_HOME="$R/rustup" CARGO_HOME="$R/cargo"
export PATH="$R/cargo/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
python3 -I "$HERE/patch_scratch.py" "$SCRATCH"
cd "$SCRATCH/inference"
echo "== $(date -u +%FT%TZ) source $(cat "$SCRATCH/SOURCE_COMMIT")"
time cargo build --release --locked -p magnitude-kernels --example metal_gemv
shasum -a 256 target/release/examples/metal_gemv
