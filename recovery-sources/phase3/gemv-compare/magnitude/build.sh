#!/bin/bash
# Build Magnitude's patched harness from a git-archive scratch copy (the checkout is never touched).
# Scratch copy: $HOME/.cache/expresso-bench/magnitude-gemv-<commit> made by
#   python3 -I ../../../phase3-anchor/kernels/make_magnitude_survey_patch.py <checkout> <scratch>
# Toolchain: the isolated arm64 Rust 1.91.1 under ~/.cache/expresso-bench/rust (matches rust-toolchain.toml).
set -euo pipefail
SCRATCH="${1:-$HOME/.cache/expresso-bench/magnitude-gemv-e103c75c2}"
R="$HOME/.cache/expresso-bench/rust"
export RUSTUP_HOME="$R/rustup" CARGO_HOME="$R/cargo"
export PATH="$R/cargo/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
cd "$SCRATCH/inference"
echo "== $(date -u +%FT%TZ) source $(cat "$SCRATCH/SOURCE_COMMIT")"
rustc -vV
echo "== $(date -u +%FT%TZ) cargo build --release --locked -p magnitude-harness"
time cargo build --release --locked -p magnitude-harness
echo "== $(date -u +%FT%TZ) done"
ls -la target/release/magnitude-harness
shasum -a 256 target/release/magnitude-harness
