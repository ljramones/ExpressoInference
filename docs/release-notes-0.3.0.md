# ExpressoInference 0.3.0

**Outputs are bit-identical to 0.2.0 in both modes (the four frozen captures, 28 files), with decode +26% at 4K and +11%
at 32K** (Phase 2b, the start of Phase 3, against the qualification; measurement protocol v1).

- **The evidence for the bits:** the capture check of this release's verification (build a of the release commit): the
  four frozen captures (4K and 32K, default and fast exact mode) reproduced 28 of 28 logit files byte for byte. The
  captures are 0.2.0's own outputs: the published 0.2.0 reproduced the default-mode captures and produced the fast exact
  ones, and none has changed since 2026-12-12. With metrics on, the same 28 files were byte-identical in the
  observability slice's own check (2026-12-15).
- **The speed:** decode was 64.98 / 41.65 tok/s at 4K / 32K at the start of Phase 3 (the 2b head, 2026-12-13,
  `generate()` after a warm-up, medians of 5 runs, display off) and is 81.56 / 46.23 tok/s in the qualification (below).
  The two use different methods, as noted under the table.

Phase 3: decode speed. The engine pipelines decode and uses new fast kernel routes, and it adds an observability slice.
Requires DynamisMLKernels 0.2.1, DynamisGPU 2.1.0 and Vectrix 5.0.0.

## Speed (M4 Max, Llama 3.1 8B Instruct Q4_K_M)

From the matched three-engine qualification of 2026-12-15: one request per fresh process, a raw 4K or 32K prompt, 128
greedy tokens, decode straight after the prefill with no warm-up, display off, the engines interleaved by a recorded seed
in the same timing windows, medians of 15 valid runs per engine (measurement protocol v1).

| Engine | Decode tok/s 4K / 32K | % of floor 4K / 32K | Prompt tok/s 4K / 32K |
|---|---:|---:|---:|
| ExpressoInference 0.3.0, default mode | 81.56 / 46.23 | 84.4% / 82.7% | 710 / 438 |
| ExpressoInference 0.3.0, fast exact | 75.32 / 46.39 | 78.0% / 83.0% | 263 / 132 |
| llama.cpp b12977 | 81.20 / 42.71 | 84.1% / 76.4% | 832 / 413 |
| MLX 0.32.5 (its own 4-bit format) | 91.62 / 50.92 | 87.6% / 87.0% | 903 / 529 |

- At the start of Phase 3 (the 2b head) decode was 64.98 / 41.65 tok/s, measured another way (`generate()` after a
  warm-up, 5 runs); 0.2.0's own gate campaign measured 64.8 / 41.4.
- **Against llama.cpp:** parity at 4K (ratio 1.004). At 32K the median ratio is 1.082, but it reflects fewer slow-state
  runs of ours in this sample (4 of 15 against 8 of 15; not a significant difference). Within each GPU state llama.cpp is
  faster (ours ÷ llama.cpp 0.991 fast, 0.965 slow), so this is parity at 32K, not a lead.
- **Against MLX:** 3.1 points below MLX's % of floor at 4K and 4.3 at 32K. MLX streams about 8.6% fewer bytes per token,
  so its raw tok/s isn't like for like; % of floor is.
- The qualification ran with Finder using about one core and a Docker VM at about 30% CPU on the machine; the load was the
  same for all engines, which ran interleaved. Later measurements run under protocol v2 (a CPU-idle check before every
  process) and name their protocol version when they are compared with these figures.

## What changed

- **Pipelined decode.** `generate()` encodes and submits step n+1 before reading step n's token; step n+1 gathers the token
  on the device. The first step and a step that takes a new KV page run unpipelined; before a KV growth the pipeline
  drains; at a stop the extra step is discarded. `model.pipelineGenerate(false)` turns it off.
- **Fast kernel routes (DynamisMLKernels 0.2.1, native Metal, bit-identical to the generic kernels):** the fast RMS norm,
  the one-row SKINNY entry in llama.cpp's launch geometry, and the g1c fused up/gate grouping.
- **The stacked q|k|v projection** for the 16 layers whose q, k and v share a block format: one decode dispatch instead of
  three. The other 16 layers (Q6_K v) keep three dispatches; a combined route for them was measured slower.
  `-Dexpresso.fusedQkv=false` turns it off.
- **Decode pipelines are created at load** (`-Dexpresso.eagerPipelines=false` restores lazy creation): no pipeline is
  compiled inside a decode step.
- **Observability (off by default):** `-Dexpresso.metrics=true` or `model.collectMetrics(true)`; `model.metrics()`,
  `Session.lastRequest()`, and five JFR events (`org.dynamisengine.expresso.Prefill`, `DecodeStep`, `Sampler`, `KvGrowth`,
  `Admission`). The metrics read only values the host already holds after a step: with metrics on, the four frozen
  captures are byte-identical, and the overhead is +0.069% of a 4K step.
- **A reproducibility receipt per request:** `Session.lastReceipt()` (engine and contract versions, numeric mode,
  sampling and execution settings, a digest of the prompt).
- **Per-step GPU time of `generate()`** in `Session.lastGeneration()`.
- `-Dexpresso.foldRopeKv=true` folds RoPE and the KV write into the q|k|v projection (bit-identical; off by default).

## Fast exact mode: purpose and prompt cost

Fast exact mode is for audit/replay and cross-device verification: it gives the same bytes on every supported device. It
is not tuned for interactive use. Its decode is close to the default mode's (1.083× the default per-token time at 4K,
0.996× at 32K), but its prompt processing is much slower: 263 tok/s at 4K and 132 tok/s at 32K, against 710 and 438 (2.7×
and 3.3× slower). At 32K the time to the first token is 248 s, against 74.8 s in the default mode. A later phase (7b) sets
a prompt target for fast exact after a profile of its prompt path.

## Comparing time to first token with other engines

Our time to first token is measured through `generate()` from an empty session: it includes about 75 ms of method overhead
at 4K beyond the prompt pass itself (1.3%; at 32K under 0.03%). llama.cpp's figure is its prompt-evaluation time. Compare
prompt rate with prompt rate (the table above), or note the difference beside a TTFT column.

## Load time and GPU memory

A model load (`LlamaModel.open`) takes about 15.4 s on an M4 Max with the 8B Q4_K_M model when the model file is in the
page cache, 1.2–1.3 s longer than the Phase 2b build. A first load that reads the file from disk takes several
seconds more. Two new GPU buffers cause the increase: the stacked q|k|v weight for 16 layers and the token-embedding table
on the GPU (pipelined decode). Both are repacked at load, and together they use about 0.52 GB more GPU memory (about
226 MB and 296 MB). Most of the load is the single-threaded repack of the GGUF weights; a parallel repack and a
repacked-weight cache are planned. `LoadTimes.matrixRepackNs` counts only the per-weight repack, not these two buffers.

## Known limitation: an admission ends at truncate, a finished question or close

`Session.admit(n)` reserves KV pages so that appends up to that length cannot run out of KV. The reservation ends when the
session calls `truncate(r)` (pages after the retained prefix are released, reserved pages included), when a question on
the session is finished (the question's branch gets no reserved pages, and committing it replaces the session's
sequence), or at `close()`. After such a call, a later pass that needs a page throws `KvCapacityException` when the pool is
full; it never writes or reads a page that the session no longer holds, and it never produces wrong tokens. Admit again
after these calls if the guarantee is needed. A refused pass or step changes nothing, but earlier passes or steps of the
same call stay in KV. A fix that keeps the reservation across truncate and finish() is planned.

## Verification

- The four frozen captures on build a of the release commit: 28 of 28 logit files byte-identical (default and fast
  exact, 4K and 32K).
- Routes: in every timed run of the qualification, the engine's kernel routes were the expected ones.
- Bits for 1–16 packed rows at a 32K prefix: 90 of 90 rows identical to one-token appends, in both modes.
- Shader and pipeline provenance: per-kernel source hashes and the exact pipeline inputs are recorded for the qualified
  build and compared at the release commit.
