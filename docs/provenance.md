# Provenance

ExpressoInference was split out of the NNJava repository (`https://github.com/ljramones/NNJava`, local checkout `NeuralNetworks`) on 2026-12-07.

| Item | Value |
|---|---|
| Source repository | NNJava (`NeuralNetworks` checkout) |
| Source branch and commit | `perf/step24` at `b1a4c5c512ccd947707b00b7e9965d46646bf3ca` (Step 24 delivery) |
| Source path | `nnjava-gguf-metal/` |
| Source tree | `9e847e4b4f452c970048beee45c8c9690b017129`, identical to this repository's import commit |
| NNJava `main` at split time | `559b2bfa84f354c9bc6b46ad54bad428f11d7e4b` (contains the older Step 12 version of the module) |

The import commit brings in every NNJava commit that touched `nnjava-gguf-metal/`, rewritten with `git filter-repo --subdirectory-filter` so the module sits at the repository root. Each imported commit carries `NNJava-Original-Commit` and `NNJava-Original-Path` trailers. The 21 class files of the first packaged build are byte-identical to the module built from the source commit; only the JAR manifest's automatic module name and Maven metadata differ.

| Imported commit | NNJava commit | Subject |
|---|---|---|
| `49fd1fa742` | `df3b10e701` | Add checkpoint-native Llama 3.1 byte-level tokenizer and parity oracle |
| `51749bbc69` | `55c543a360` | Add a packaged checked Metal session for Llama 3.1 GGUF inference |
| `0ad57fb05f` | `99817d746c` | Gate public measurements on matching logits and overlapping session admission |
| `f8c503a6c6` | `b4b8680add` | Measure live seeded generation from resident 4K and 32K prefixes |
| `980768b55f` | `2a4e8ac301` | Fuse the checked single-row Q4_K up and gate on M4 Max |
| `ce00937686` | `7af92f1f99` | Enforce the GPU owner thread before changing session or device state |
| `60ef88f3d4` | `b5940ae2b1` | Timestamp the full sampled generation window in the public consumer |
| `b729201bf7` | `c7b003edf3` | Package the Metal inference adapter with the Step 17 GPU runtime |
| `1d5164f2b5` | `2de5ae1f5a` | Use fixed-dispatch quantized projections for single-submit Metal inference |
| `f15e1f0270` | `2438b75a49` | Batch checked rotations during single-token Metal decode |
| `591c58005f` | `d56ee54c25` | Support cancellable batched private prompts on resident Metal sessions |
| `645864dab3` | `caa5cd84d9` | Isolate recoverable multi-session errors and drain on device failures |
| `eb9b19f60a` | `ee0094f238` | Qualify mixed-policy packed readouts against each ordinary session |
| `e3d1a95b9d` | `a83ce8358a` | Clarify shared session lifetime and inherited prefix precision |

NNJava keeps one maintained implementation of its own framework features, including its tensor-based GGUF reader, `GgufLlamaCheckpoint`, generation sessions and GPU backend. Those are separate from this engine and were not moved.
