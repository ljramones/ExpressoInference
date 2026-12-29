# ExpressoInference roadmap

The phase plan: each phase's goal, dependencies, scope, exit gate and relative size. It is updated at every phase gate,
and the README's "Roadmap and status" section summarises it. Sizes compare phases with one another and carry no time
estimate. The README shows recorded gate dates only: its earlier projected dates lapsed and were withdrawn on
2026-12-29, and the phase record below is the authoritative status.

## Handoff to Barista and Cupping (2026-12-16)

EI 0.3.0 closed Phase 3 at tier 2. Barista B0–B2 keeps its 0.2.0 blocking-generation baseline for the direct and loopback comparison on the approved M4 Max. Use the shared GPU lock between engine timing windows. Evaluate 0.3.0 separately before changing the pin. Two requests must share one model load and use distinct sessions. [Barista roadmap](https://github.com/ljramones/Barista/blob/main/docs/roadmap/Barista-Roadmap.md)

Phase 5 can overlap Phase 4 once 1, 2b and 3 are available. The Phase 4 result and the serving prerequisites below gate 5b-1. Barista can exercise committed streaming and cancellation on that bundle and chat on Phase 5 with 5b-2. B3 closes after both. As of 2026-12-16, the README projected Phase 4 at ~2026-12-21, Phase 5 at ~2026-12-23 and Phase 7 at ~2026-12-30; those projections lapsed and were withdrawn on 2026-12-29, and no phase without a recorded start has a projected date. Both 5b-1 and Barista 1.0 have open dates. [Engine status](../README.md#roadmap-and-status) · [Phase record](#order-and-dependencies)

EI can release independently. For integrated B4/S6 qualification, pin one EI bundle, Barista build and Cupping scanner candidate. Link the canonical scan report, service admission decision and generation receipt by digest or stable ID. Record the GGUF SHA-256, scanner rules and profile, tokenizer, selected template, renderer and policy versions alongside the builds. Barista owns B9 implementation. Cupping supplies the scanner and supporting qualification evidence. Cupping S6 records separate decisions for scanner distribution, Barista admission and EI compatibility. Barista owns Q1–Q6. The maintainer approved Q6 on 2026-12-16. Under the registered paired protocol, the median served/direct decode throughput ratio must reach 0.98 separately at 4K and 32K on the same incremental path. Phase 3 rates describe standalone decode. [Cupping roadmap](https://github.com/ljramones/Cupping/blob/main/docs/roadmap/Cupping-Roadmap.md)

## Research handoffs · 26 and 29 December 2026

The [research log and topic index](research-log.md) connects the published performance record to the open engine decisions. NNJava coordinates tokenizer planning, training, export and model semantics in its [coordinating roadmap](https://github.com/ljramones/NNJava/blob/main/docs/roadmap.md).

The 29 December EI-IRX handoff carries the corrected Inferrax findings, llama.blood's feasibility review (SPA-0) and SPA-1 into four investigations and a Phase 7 revisit. Ordinary deterministic single-token execution with speculation off becomes the exactness reference for every new path, and evidence is qualified in order: bits, then repeatability, then timing. After independent review, the maintainer adopted the Phase 4 gate decisions of 29 December prospectively: A5 and A6 restored, the Bits gate strengthened, both audits required before performance sign-off, and EI-IRX-3 planned as the first diagnostic. No experiment is authorized, and nothing has been run or measured. [EI-IRX assessment plan](research/ei-irx.md) · [Gate decisions](research/ei-irx.md#phase-4-gate-decisions) · [Phase 4](#phase-4-speculative-i-prompt-lookup-drafter) · [Phase 7](#phase-7-batched-decode-across-sessions) · [Phase 10](#phase-10-moe-qwen3-30b-a3b-then-mixtral)

## Order and dependencies

| # | Phase | Depends on | Relative size |
|---|---|---|---|
| 1 | Measurement and public benchmark baseline (**closed 2026-12-09**) | — | M |
| R | Tag NNJava, ExpressoInference and NNJavaBridge 0.1.0 (**done 2026-12-09**) | 1; NNJava `metal-q4-fixed` re-baselined | S |
| 2a | Determinism foundation: the window for changing summation order | 1 | L |
| 2b | Serving foundation (order-preserving) | 2a | M |
| 3 | Decode efficiency to parity (order-preserving only) | 2b | M–L |
| 3·O | Observability: a Phase 3 slice after its gate work, off the critical path; Phase 7 extends it (added 2026-12-13) | 2b | S |
| 4 | Speculative I: prompt-lookup drafter | 2b | M |
| 5 | General llama (with 5b-2, chat rendering for Barista) | 1, 2b, 3 | L |
| 5x | Shared tokenizer adapter and qualification for the current Llama model | Published Burr T3 artifact, pinned identity and engine gates A–E | S |
| 5b-1 | Engine API for Barista, current Llama model: incremental output, cancellation, finish reason and receipt, inspection, release, capabilities (2026-12-14; the server is Barista's B3) | 3, 4, qualified 5x; 2b's admission and sampler; 3·O's receipt; 3's sampler fix | S |
| 5b-2 | Chat rendering and exact prompt length for Barista (with Phase 5) | 5 | S (within 5) |
| 6 | Families: Qwen3 dense, Gemma 3 | 5 | M–L |
| 7 | Batched decode across sessions, within the invariance width | 2b, 4, 5, 5b-1 | M |
| 8 | Structured output | 2b, 4, 7 | M |
| 9 | Speculative II: Llama 3.2 1B drafter | 4, 5, 7 | M |
| 10 | MoE: Qwen3-30B-A3B, then Mixtral | 6, 7 | L |
| 11 | gpt-oss (added 2026-12-11) | 10 | L |
| 12 | Hybrid linear attention: Qwen3.5, Qwen3-Next (added 2026-12-11) | 6 (dense hybrids); 10 (MoE hybrids) | L |
| 13 | Native compilation and deployment: GraalVM Native Image (added 2026-12-14) | 5, 5b-1 (and Barista's B3 server for 13.6); the feasibility spike 13·S | L (to be confirmed at Phase 5's gate, from the spike) |
| 13·S | Native Image feasibility spike, and a CI native-image smoke job kept through Phases 6–12 (added 2026-12-14) | 5 | S |
| PM | Precompiled Metal shaders (metallibs / binary archives), independent of GraalVM (added 2026-12-14) | — (earlier than 13; any time) | S (proposed) |
| LC | Long context: quantized KV cache, opt-in (added 2026-12-11) | 7 (or earlier: an open decision for Phase 5's gate) | M |
| KVC | Whole-context KV cache compression: INT8 formats G and H over prefill and decode, opt-in; an independent research and development track (added 2026-12-23) | — (independent; a prerequisite of no phase) | L (proposed) |
| KVR | Select historical blocks and reuse a selection across decode steps, opt-in | Independent Metal study, optional combined arms | L (proposed) |
| SPA | Measure five-row weight reuse, then evaluate shared historical reads | SPA-1 reported 2026-12-26: bits pass, no qualified timing. Its matched R4/R5 timing and SPA-2 through SPA-4 proposed ([SPA-1](research/shared-reads.md#spa-1-five-row-skinny)) | Research |
| IRX | EI-IRX-1 to EI-IRX-4: memory-traffic and synchronization audits, the batch-invariant verification arm test, MoE residency (proposed 2026-12-29; Phase 4 decisions adopted 2026-12-29; none run; [plan](research/ei-irx.md)) | EI-IRX-3 first: 2b, released 0.3.0 as the reference and the Phase 4 port as the candidate once its provenance is established. EI-IRX-2 and EI-IRX-1: after EI-IRX-3's first probe. EI-IRX-4: 10, only if expert residency is introduced | Research |
| QT | Track: quant-type coverage, cross-cutting (added 2026-12-11) | per format | per format |
| — | Deferred: CUDA / DGX Spark; MLA; dynamic sparse attention | — | prerequisites only |

Sizes compare phases with one another (S < M < M–L < L) and carry no time estimate. Phase 4 depends only on Phase 2b, so it could run alongside Phase 3 if a second implementation track becomes available.

**Phase record.** No durations are estimated. As each phase completes, record its actual dates and how many gate attempts it took.
- **Gate attempt:** one complete evaluation of the phase's exit gate (a gate campaign or review) that ended in pass or fail.
- **Start:** the date work on the phase began. **Gate:** the date the gate passed or the maintainer closed the phase.

| # | Start | Gate | Gate attempts | Notes |
|---|---|---|---:|---|
| 1 | 2026-12-08 | 2026-12-09 | 2 | Campaign 1 (2026-12-08/09) failed the two timing criteria, and the harness was fixed (PR #4). Campaign 2 (2026-12-09) passed everything except the 32K timing criteria, which the maintainer moved to Phase 2b. |
| R | 2026-12-09 | 2026-12-09 | 3 | NNJava `v0.1.0` (`c9aa0b1`), ExpressoInference `v0.1.0` (`32f9a09`) and NNJavaBridge `v0.1.0` (`a351605`) published. Every bundle was reproducible and leak-scanned, and every download verified. NNJava took 3 attempts: build-info wasn't reproducible and the verifier missed a module, then a scratch path was found. The bridge took 2 (bundle README title). Along the way: the DynamisGPU rename fixes, the home-path guard in all six repos, and the bounds derived from the spread across orders. |
| 2a | 2026-12-09 | 2026-12-12 | 1 | GO from the maintainer 2026-12-09. Design rules added at the start: the per-operation admission thresholds and a partition count set by key count. W1 (the C2.1 GEMV order) done 2026-12-09: DynamisMLKernels #7, `phase2a/w1-report.md`; 4K decode 0.5–1.3% below 0.1.x. Released DynamisMLKernels `v0.2.0` and ExpressoInference `v0.2.0`; the contract v2 captures frozen in both modes. Gate passed 2026-12-12 on the published 0.2.0: decode 1.059× (4K) and 1.073× (32K) PR #5, 32K prompt 466.8 tok/s. |
| 2b | 2026-12-12 | 2026-12-13 | 1 | Correctness gates all met in both modes (bits 28/28 on the final head; growth, admission, forks, masks and bias, zero allocation). Timing from an overnight run (138 runs at 32K, display on/off blocks) and a 16K probe. Long-context stability met within each display state (0.47% and 0.60% across sets). Growth pause 190–198 ms at 32K and 734–743 ms at 128K. The 1K–32K straight-line fit was not met as specified (+2.60% at 16K), explained by a GPU clock state; the maintainer closed the row with that exception. The 32K flip was diagnosed as a GPU clock state. EI #23 `c9e194d`, NNJava #27 `a58d64b`. Evidence: `phase2b/gate-evidence-2b-2026-12-12.md`. |
| 3 | 2026-12-12 | 2026-12-15 | 1 | Closed at tier 2 at both depths (the maintainer's gate decisions, 2026-12-15): decode 81.56 tok/s at 4K and 46.23 at 32K, against tier 2's 78 and 45.3. Fast exact within D8's bound (decode time 1.083× default at 4K and 0.996× at 32K; limit 1.15). The warm load (≤ 3 s) was missed and is carried forward to the post-gate load item (cause: the single-threaded repack). Released DynamisMLKernels `v0.2.1` and ExpressoInference `v0.3.0` on 2026-12-16; outputs bit-identical to 0.2.0 in both modes. [0.3.0 release notes](release-notes-0.3.0.md) |
| 4 | — | — | — | |
| 5 | — | — | — | |
| 6 | — | — | — | |
| 7 | — | — | — | |
| 8 | — | — | — | |
| 9 | — | — | — | |
| 10 | — | — | — | |

**What the 2026-12-08 revision added beyond the addendum:**
- **The attention kernel takes the later families' parameters from the start:** head dim 64/128/256, any GQA group, and a key window for Gemma 3's sliding-window layers. Without them, Phase 6 would need another versioned window.
- **The device sampler keys its draws on absolute position,** so Phase 4 can accept draft tokens while they match the sampler's draw and keep sampled output byte-identical to plain decode. For a deterministic drafter this accepts exactly as often as rejection sampling.
- **Phase 4's verify-cost gate covers k ≤ 4 drafts, not k ≤ 8.** Past about 5–9 rows, a SKINNY pass on this GPU stops being limited by memory bandwidth and becomes limited by compute.
- **Segmented KV (amendment C) needs a way for kernels to reach several buffers.** DynamisGPU's Metal backend has no argument buffers (CODE: bindless descriptors exist only in `dynamis-gpu-vulkan`).

**What the 2026-12-09 revision adds** (the maintainer's decisions on the overnight hand-off and the second review):
- **Phase 2 splits into 2a and 2b.**
  - **2a** holds everything that changes summation order, and its gate closes amendment A's window.
  - **2b** holds the order-preserving serving pieces, gated on byte identity with 2a's capture.
- **2a defines one m ≤ 16 GEMV order** (appendix item 6, lanes per row) for every GEMV, including the vocab head. 2b's multi-row head reproduces 2a's per-row bits. This removes the structural cap on Phase 3's speed gate.
- **2a rewrites prefill attention.** At 32K most of the time-to-first-token gap to MLX is attention (85.9 s against 61.4 s), and outside a versioned window it can't change. Prefill GEMM stays out.
- **2a's sampler is Gumbel-max,** with counter-based noise keyed on (seed, absolute position, token id). Temperature, top-k, top-p and masks are applied before the argmax. A drafter that samples with the same noise keeps output byte-identical and is accepted almost as often as a sampled draft under rejection sampling (Phase 9).
- **2b's KV segment design waits for a placement probe:** does the 32K slow state follow the KV allocation within one process? 2b's gate also takes over Phase 1's 32K stability criteria.
- **Phase 3's speed gate is restated in tok/s against the PR #5 record,** with a written fallback.
- **Phase 7:**
  - a draft-width policy for speculation inside the shared 16-row budget;
  - a gate that throughput with lookup on is never below lookup off;
  - an optional prefix index that reuses only full, chunk-aligned prefill pages.
- **Phase 9 uses the coupled drafter** and drops the opt-in rejection-sampling mode.

### Phase 1: Measurement and public benchmark baseline

- **Status: closed 2026-12-09 (the maintainer).**
  - **Record:** campaign 2 at `4a31202`, published in ExpressoInference PR #5 (`bench/results/2026-12-09-m4max`).
  - **Passed:**
    - the reproducible tables;
    - byte identity at 4K and 32K;
    - every oracle and tokenizer gate;
    - `Q4-FP16-LONG`;
    - cooled stability at 4K (0.81%).
  - **Moved to Phase 2b's gate:**
    - cooled spread at 32K (5.92%);
    - the smooth fit (24K +2.19%, 28K +2.97%, 32K −2.16%).
  - **Why they moved:** both come from per-process variation at 32K, which the diagnostics characterize but do not explain.
  - **Added beyond the plan:** a CI-overlap validity check (runner `_diag` logs).
- **Goal:** One command produces the public, reproducible tables that every later gate uses. The three products are then ready to tag.
- **Depends on:** nothing.
- **In:**
  - **Harness:**
    - **Engines:** ours, llama.cpp and MLX.
    - **Depths:** 1K, 2K, 4K, 8K, 16K and 32K, plus depths off the benchmark set.
    - **Method:** ABBA pairing in two modes: cooled (90 s idle before each run) and sustained (back to back).
    - **Validity checks:** AC power, sleep, CI overlap, GPU lock.
    - **Reports:** decode, prompt processing, time to first token, inter-token latency (p50/p95), load time and memory high-water.
  - **Run metadata (decision 8):**
    - **Recorded per run:** power mode (from `pmset -g`), macOS build, machine, cool-down, and every input's SHA-256.
    - **Power mode:** runs outside High Power are refused. When this plan was written, `pmset` reported `powermode 0` (Automatic); High Power is now set for use on AC.
  - **Durable oracle (amendment D):**
    - **llama.cpp:** built from a pinned source commit, with the build recipe and binary SHA-256 recorded.
    - **MLX:** mlx and mlx-lm versions and the model revision pinned.
    - **Tokenizer parity:** repoint the test at the source build. Today `src/test/tokenizer/verify.py:12-18` requires the Homebrew `libllama.dylib` with SHA `aef3e6fe…`, which is gone, and `Llama3CharacterClasses.java` cites `b1b770d9`.
  - **Publication (decision 5):** model SHA-256s and download steps, never weights. This M4 Max only.
  - **Engine observability API:** time to first token, inter-token latency, per-step GPU time (`profile()`) and KV high-water.
  - **Per-kernel floor table:** probed stream bandwidth and launch cost, rotating weight copies so they don't stay cached, with the default and reproducible tiers side by side. That publishes the cost of exactness.
  - **De-gate `longPagedDecode`:** extend it to every depth where it's valid, with byte-equality tests across depths, or delete it.
  - **Release preparation (decision 7):**
    - close `Q4-FP16-LONG` by tier (decision 3; question 1);
    - add release tooling to ExpressoInference: a reproducible bundle like the runtime releases;
    - pin DynamisMLKernels 0.1.0 in NNJava's manifest and fix the `release-guide.md` pins;
    - build NNJavaBridge CI against pinned upstream commits instead of floating `main`;
    - correct the stale 32K claim in `runtime.md`.
- **Out:**
  - kernel optimization beyond de-gating;
  - new models;
  - Magnitude's kernel probes (amendment E).
- **Exit gate:**
  - **Reproducible tables:** one command regenerates every table from SHA-256-pinned inputs in High Power mode, with metadata.
  - **Stability:** cooled decode varies by ≤ 1% across repeats, with sustained numbers reported beside them.
  - **No depth-specific routes:** decode at every depth from 1K to 32K lies within 2% of a smooth fit.
  - **Bits unchanged:** 4K and 32K outputs stay byte-identical to today's frozen capture.
  - **Oracle:** tokenizer parity and every llama.cpp gate pass against the source-built llama.cpp.
  - **`Q4-FP16-LONG` closed** in NNJava's manifest, with both tier gates passing in CI.
- **Risks:**
  - **Throttling:** High Power mode may not remove sustained throttling. Sustained numbers would then stay 10–15% below cooled, and both get published.
  - **Oracle drift:** a source build can differ from the Homebrew bottle. The stored reference fixtures stay as recorded and are only re-verified.
  - **Depth coverage:** the fast long-decode route was qualified only at benchmark depths, so extending it needs equality tests at new depths.
- **Size (relative):** M.

### Release 0.1.0 (after Phase 1's gate)

- **Goal:** Consumers can depend on NNJava, ExpressoInference and NNJavaBridge without building from source (decision 7).
- **Depends on:**
  - Phase 1;
  - NNJava's `metal-q4-fixed` re-baselined with a documented bound (decision of 2026-12-09). The FP64 per-operation check passed; the change is NNJava PR #16, to merge.
  - ExpressoInference PR #5 (the Phase 1 baseline), to merge.
- **In:**
  - tag 0.1.0 in dependency order: NNJava, then ExpressoInference, then NNJavaBridge;
  - publish GitHub bundles, double-built and SHA-verified like the runtime releases;
  - NNJavaBridge pins the two released bundles.
- **Exit gate:**
  - two builds produce identical assets;
  - the published downloads verify;
  - the bridge's single-process test passes against the released bundles.
- **Risks:** NNJava's `release_support.py` may surface checks other than `Q4-FP16-LONG`.
- **Size (relative):** S.

### Phase 2a: Determinism foundation (the window for changing summation order)

- **Status: closed 2026-12-12 (the maintainer).**
  - **Record:** ExpressoInference `v0.2.0` (`fe41aef`) on DynamisMLKernels `v0.2.0` and DynamisGPU 2.1.0, as published; the frozen captures `4k-engine-v2`, `32k-engine-v2` and their fast exact twins.
  - **Passed:**
    - decode no slower than PR #5 on the 32K protocol: median pair ratios 1.0591 (4K) and 1.0734 (32K), 5 ABBA pairs each, ±1.6%;
    - prompt bars: 722.7 tok/s at 4K, 466.8 tok/s at 32K (time to first token 70.2 s);
    - batch invariance on every row of passes of 1–16 rows from 1–8 sessions, at 4K and 32K prefixes, in both modes (a 17-row control differs);
    - the llama.cpp gates and tokenizer parity, byte-identical captures in both modes;
    - NNJava's tiers on the released bundles: throughput and FP32 KV, and the exact tier bit-identical to its CPU twin on Metal, MoltenVK and lavapipe.
  - **Moved to Phase 2b:** the cause of the 32K two-state flip. It did not appear in the gate campaign (every 32K run in one state), so the campaign neither confirms nor rules out the power-state hypothesis it logged.

- **Goal:**
  - make every reduction order that existing models keep: batch invariance for 1–16 rows, one m ≤ 16 GEMV order, the decode and prefill attention kernels, and the sampler's draw;
  - re-qualify and freeze the capture that every later phase gates on.
- **Depends on:** 1 (harness, pinned oracle for re-qualification, the PR #5 baseline).
- **In:**
  - **Invariance width of 16 rows (amendment B):**
    - **any pass of 16 rows or fewer** (decode, verify, batched decode, prefill remainders, short appends and question groups) runs SKINNY and the new decode attention, with no device-profiled cutoff;
    - **above 16 rows:** decode-form rows run as 16-row SKINNY passes, and prefill-form rows run TILED (or the 512-row FP16 reconstruction) with prefill attention. The prefill contract covers them (amended 2026-12-09);
    - **recorded, not contracted:** an append of 1–16 tokens writes KV bits identical to one-at-a-time decode;
    - **speed:** 1-, 4- and 16-token appends at 4K and 32K are no slower than today;
    - row-equality tests for 1–16 rows at 4K and 32K, in every row position;
    - a design note on loads wider than 16 rows. Recommendation: split them into 16-row passes, and build a TILED variant that sums in SKINNY order only if Phase 7 measures a need. Past about 16 rows, decode is no longer bandwidth-bound, so the extra width buys little.
  - **One m ≤ 16 GEMV order for every GEMV (appendix item 6):**
    - **Design:** 8–16 lanes per row with threadgroup-staged activations, defined once for every GEMV including the vocab head, and used for 1–16 rows.
    - **Expected gain:** about 0.3 ms per step at 4K.
    - **Released as a versioned contract (decided 2026-12-09):**
      - It ships in DynamisMLKernels 0.2.0 as fixed-order contract v2, succeeding `q4_0-fp16-input-fixed-block-sums-v1`. There is no engine-only variant: one library, one set of fixed-order semantics.
      - The change is scoped to the quantized GEMVs where possible, so NNJava's FP32 `GemmF16` path is not disturbed a second time.
      - NNJava regenerates its references, and both consumers re-qualify.
    - **Admission per operation (decided 2026-12-09):** the new order is measured against FP64 on real operands with the order-check tool (NNJava `docs/evidence/q4-fixed-fp32-kv-2026-12-09/order-check/`, to move into DynamisMLKernels), in units of u·Σ|a||b|, before any end-to-end re-baseline.
      - **Rule (relative; corrected 2026-12-09):** per shape, the candidate order's mean and max error must each be ≤ 0.5× those of a single sequential chain over the same operands.
      - **Shapes reported:** k = 4096 (q, k, v and o; up/gate; vocab head) and k = 14336 (down).
      - **Why relative:** normalized error grows with chain length (measured orders fit roughly √k), so an absolute bound calibrated at k ≈ 540 would depend on the shape.
      - **Recorded in contract v2:** the candidate's and the chain's mean, p99 and max per shape.
  - **Attention decode, written once (amendment A):**
    - **Kernel structure:** coalesced key reads, no in-loop barriers, key batches at fixed positions, and 1–16 query rows.
    - **Partition count (decided 2026-12-09):** a function of key count only, never of the device. For example, power-of-two steps from 16 up to 128 partitions as the key count grows.
      - This keeps the order deterministic and device-independent, while keeping parallelism at long context.
      - A fixed 16 partitions would leave about 8K keys per partition at 128K.
      - The step boundaries are part of contract v2, and tests cover keys on both sides of each boundary.
    - **Shape parameters for every planned family:** head dim 64, 128 or 256; any GQA group; a key window [start, end) for sliding-window layers. 8B specializations are allowed only if byte-equal to the generic kernel.
    - **Order depends only on key count and position,** so decode, verify and batched rows produce the same bits.
    - **Segment indirection from the start:** pages are addressed through a page → (segment, page) table, so Phase 2b's segments don't edit the kernel.
      - **Not built (found 2026-12-12):** C2.4 and C2.5 index a flat page table into one KV buffer per layer. Amendment C was restated so that 2b needs no segments (Phase 2b).
    - **Expected gain:** about 1.2 ms per step at 4K and 1.45 ms at 32K (appendix).
  - **Prefill attention:**
    - **Why now:** amendment A allows order changes only inside a versioned window. Doing it in v2 avoids opening a v3 just for prefill.
    - **The gap is mostly attention:** our prefill cost per token grows by 1.17 ms from 4K to 32K; MLX's grows by 0.75 ms (PR #5).
    - **Scope:** the kernel is rewritten with the decode kernel's shape parameters.
    - **Matrix units allowed (D1, 2026-12-09):** default mode may use SIMD-group matrix units, recorded in contract v2 as a device-order exception. This is same-device deterministic, consistent with decision 2. Fast exact mode uses the fixed-order portable flash.
    - **Out of scope:** prefill GEMM, which improves later only through result-preserving tile and threadgroup tuning.
  - **Prefill contract:**
    - **Committed:** a token's KV bits depend on the token history and the prefill chunking. The same input with the same chunking gives the same bits, and a test shows it.
    - **Not committed:** invariance between prefill and decode, because it needs SKINNY order at large row counts. Its cost is measured and documented.
  - **Precision of intermediates at fusion boundaries (decided 2026-12-09):** values crossing a fused-kernel boundary stay FP16, rounded in registers, as today. For example, the fused up/gate kernel rounds the up projection to FP16 before the gate uses it.
    - **Recorded in contract v2:** these are the rounding points Phase 3's fused kernels must reproduce, and that its byte-equality tests against the unfused composition check.
  - **Fast exact mode:** for m ≤ 16, use SKINNY (already FIXED), the new attention kernel and fixed-order norms, replacing reproducible mode's TILED pinning. Measure its decode cost at 4K and 32K against decision 2's 15% bar.
  - **Device sampler:**
    - **Draw:** Gumbel-max with counter-based noise over the full vocabulary, keyed on (seed, absolute position, token id). Temperature, top-k, top-p and masks are applied to the logits before the argmax.
    - **Why it belongs in the window:** the draw fixes every seeded sampled output, so changing it later would change them all.
    - **What the shared noise buys:** a drafter that samples with the same noise is accepted whenever it draws the target's token (Phase 9), so acceptance approaches that of a sampled draft under rejection sampling.
    - **Literature, to verify before citing:** this is believed to be "drafter-invariant speculative decoding" (Daliri, Musco and Suresh, 2024), with P(match) ≥ (1 − TV)/(1 + TV).
    - **Modes:** argmax, temperature, top-k and top-p on the device. Logits readback becomes optional.
  - **Re-qualification:** every llama.cpp gate at 4K and 32K, then freeze the new capture.
- **Out:**
  - Phase 2b's order-preserving pieces: the multi-row head, KV growth, masks, fork seeds, zero allocation;
  - prefill GEMM work;
  - speculative logic, the batch scheduler and grammar;
  - Phase 3's speedups.
- **Exit gate:**
  - **Batch invariance:** with 1–16 packed rows, every row is bit-identical to its solo computation at 4K and 32K.
  - **GEMV order:**
    - every GEMV, including the vocab head, uses the one m ≤ 16 order, and its decode effect is recorded;
    - aggregated per shape class (W1's pre-stated rule), on captured 8B operands, the order check finds the new order's mean and max error each ≤ 0.5× those of a sequential chain (u·Σ|a||b|), at k = 4096 and k = 14336. The measured values are recorded in contract v2;
    - DynamisMLKernels 0.2.0 (contract v2) is released;
    - NNJava's references are regenerated, and its tier gates pass on v2.
  - **Attention:**
    - a query row gets the same bits alone, in a verify pass and in a batch;
    - the partition count is a function of key count alone: the same under the M4 Max and portable profiles, and pinned by tests on both sides of each step;
    - pages are reached through the segment table (superseded 2026-12-12: the table is flat, one buffer per layer, and amendment C no longer needs segments).
  - **Prefill:**
    - 32K prompt processing ≥ 450 tok/s, giving a time to first token ≤ 73 s (PR #5: 381.6 tok/s, 85.9 s). Accepted 2026-12-09 as derived. It means "match MLX's prefill attention, GEMM unchanged": a linear-plus-quadratic fit puts MLX's attention at about 28 s at 32K, ours at about 1.5× that, and our linear (GEMM) part at about 42–44 s.
    - 4K prompt processing no slower than PR #5 (687 tok/s).
  - **Re-qualification:** every llama.cpp gate and tokenizer parity pass, and the new capture is frozen.
  - **Speed:** default-mode decode is no slower than PR #5 at 4K or 32K, using the 32K protocol.
  - **Fast exact mode:**
    - bit-identical across Metal, MoltenVK and the CPU reference at the kernel level, on 8B shapes;
    - its decode cost at 4K and 32K is recorded;
    - cross-device identity is claimed only if the cost is ≤ 15% at both.
  - **Device sampler:**
    - its tokens equal a CPU reference of the same sampler across 10,000 seeded draws in each mode;
    - host overhead per token is ≤ 0.2 ms (0.5–1.2 ms today).
- **Risks:**
  - **Attention is the largest single change.** Anything it misses, such as a head dim, windows or a scale convention, would need another versioned window (v3), with full re-qualification. Mitigation: design in Phase 6's parameters now.
  - **Prefill attention widens the window.** If its speed gate misses, the window still closes at 2a's gate, and prefill attention stays at what 2a delivered.
  - **The GEMV order reaches NNJava** through DynamisMLKernels' FIXED tier and NNJava's reference generator. It is decided: contract v2 in DynamisMLKernels 0.2.0, with both consumers re-qualifying. The per-operation order check keeps that re-baseline cheap.
  - **Fixed-position key batches** may cost some speed at short contexts.
  - **Fast exact mode may miss 15%.** The claim then stays same-device, which is decision 2's agreed fallback, not a failure.
- **Size (relative):** L.

### Phase 2b: Serving foundation (order-preserving)

- **Goal:**
  - add the serving pieces later phases need, each gated on byte identity with 2a's capture;
  - reach the long-context timing stability that Phase 1 did not.
- **Depends on:** 2a (capture, attention kernels, GEMV order, sampler).
- **Before 2b starts (2026-12-11):** confirm that C2.5 reads KV through the segment table.
  - **Checked 2026-12-12:** it doesn't. C2.4 and C2.5 read `(table[j / pageSize] · kvHeads + kvHead) · pageSize + j % pageSize` from one buffer per layer, with no segment field. Amendment C is restated below to need no kernel change.
- **In:**
  - **Placement probe, before the KV design:**
    - **Method:** in one process, allocate and free the 32K KV pool N times and time attention decode after each allocation.
    - **Question:** do timings split into slow and fast groups within one process?
    - **What follows:** the KV design (early reservation, pre-touching) uses the answer.
    - **First run (2026-12-09):**
      - **KV re-allocation alone:** re-allocating the 32K KV pool 12 times on one device gave attention-only steps of 11.20–11.26 ms (0.5% spread). Where the KV pool sits in memory doesn't change attention's own speed.
      - **Full reloads:** 8 full engine reloads inside one JVM gave 24.44–24.98 GPU ms per token (37.8–38.9 tok/s, 2.9% spread). The core spread follows each reload, not the process.
      - **The rare slow state didn't appear** in any of the 20 runs; the campaign saw it in 4 of 22. The one profiled pair puts it in how dispatches overlap, which an attention-only probe can't see. Its cause stays open.
      - **For the KV design:** pre-touching and early reservation aren't supported by this evidence yet.
  - **Multi-row vocab head:** up to 16 rows read the head once, reproducing 2a's per-row bits. It is fixed-order scalar, serving decode and Phase 4. Whether batching and the drafter need a matrix-unit head is decided with that configuration in Phase 7.
  - **KV growth (amendment C, restated 2026-12-12):** no segments and no kernel change. Each layer keeps one pool buffer, and C2.4 and C2.5 keep reading a flat page table.
    - **Why not segments:** (segment, page) entries would need an addressing change in both attention kernels, and DynamisGPU's Metal backend has no argument buffers. One buffer per layer also fits: a 100 GB ceiling split over Llama 3.1 8B's 32 layers is about 3 GB per layer, far below the 86.6 GB buffer maximum.
    - **Up front:** when a request's maximum length is known at the start (the usual case), the engine reserves that capacity then.
    - **Growth:** a sequence that outruns its reservation grows the pools geometrically, by reallocating and copying (bit-exact).
      - **One layer at a time,** so the extra memory at any moment is one layer's pool (about 0.5 GB at 128K for Llama 3.1 8B), not a second copy of the cache.
      - **Up to a configurable ceiling;** past it, a typed refusal.
    - **Recorded steps:** growth moves the pool buffers, so it invalidates every recorded step that binds the old ones: NNJava's throughput-tier replay now, the engine's replay in Phase 3.
    - **Forks:** a fork's flat table is the shared prefix's full pages plus its own, in the same per-layer buffer. A partly filled last page is copied, bit-exact, on its first write. `PagedKvCache` already works this way.
    - **Where the code goes:** `PagedKvCache` is in DynamisMLKernels, with a page count fixed at creation, so growth is a DynamisMLKernels change.
  - **Device logit masks and bias,** with −∞ allowed; Phase 8 builds on them. Their order is fixed in C2.7 (2026-12-11): mask and bias apply to the raw logits before scaling by 1/T.
    - **No sampler shader change (decided 2026-12-12):** the logits become fl(l + bias) before the sampler, with −∞ in place of the bias at masked tokens. For finite logits this gives C2.7's bits exactly. The logits are asserted finite, and a bias of +∞ or NaN is refused.
    - **The neutral bias is −0.0,** since x + (−0.0) = x for every x, while −0.0 + (+0.0) = +0.0.
    - **The add follows the logit's final rounding:** in the vocab head's epilogue only if it is a separate add after the GEMV's last rounding, never seeding the accumulator or contracted into an FMA. Otherwise a small separate kernel.
    - **Gate:** sampled tokens bit-identical to C2.7's reference order, in both modes.
  - **Seeds on fork (restated 2026-12-11):** a default seed per session; `fork` derives a child's default as hash(parent seed, fork number). An explicit seed passed to `generate` overrides it.
  - **No scratch allocation** per dispatch in steady-state decode, including the device sampler: it allocates about 7 scratch buffers per `encode` today, which W5's `generate()` calls every token. Its scratch is cached.
    - **Sampler settings (decided 2026-12-12):** no host-written buffer shared between encodes.
      - **In 2b, every row goes through a ring** of host-written buffers, one per encode in flight, each reused only after its encode completes. Phase 7's batching makes this the main path, so it is built and gated as a full path. Its private scratch is cached per shape.
      - **Rows that share settings, in DynamisMLKernels 0.2.1 (Phase 3):** the settings and each row's position go in the dispatch's parameter block: 36 B existing, 24 B of settings, 16 positions of 4 B, 124 B in all, within the 128 B every backend allows. An assert keeps a dispatch at 16 rows or fewer. It changes the sampler's shaders, so it waits for 0.2.1's shader rebuild, and it is measured against the ring baseline Phase 3 takes.
      - **Gate, for each path separately:** sampled tokens and logits bit-identical before and after, with several encodes in flight.
  - **DynamisMLKernels at a pinned commit (decided 2026-12-12):** the sampler and `PagedKvCache` live in DynamisMLKernels. 2b's changes there are Java only, merged to its `main`, and the engine's CI builds DynamisMLKernels at a pinned commit, as it did through 2a W1–W5, until 0.2.1 publishes them in Phase 3.
    - **Proof that no shader changed:** at every pinned commit, a manifest hash of the GPU jar's shader resources (every `.metal`, `.spv` and kernel properties file) equals 0.2.0's. The bundle hash can't serve, since it covers the Java classes too.
  - **Diagnostic: reload spread before and after removing scratch allocation.** The leading suspect for the 32K variation is attention's per-step scratch allocations: at least 2 per layer per step, growing with the split count at long context, and allocator state differs on every reload. Record the 32K reload spread before and after this item lands. If the spread collapses, the cause is found.
  - **Diagnostic: the transition effect (Phase 2a W1, 2026-12-09).**
    - **The finding:** the first 32K run after a block of 4K runs ran every kernel about 50% slow (+47–58% on RoPE, attention and RMS norm alike) in **3 of 3** blocks, across two W1 campaigns. Later 32K runs in the same block were normal. So this is systematic, not random.
    - **Fits Phase 1's slow 32K processes:** the earlier ABBA test didn't attribute them to the previous workload, but it didn't test this transition.
    - **Candidate:** the first large allocation after a smaller run, for example the 32K KV pool and scratch after 4K-sized processes.
    - **The KV growth work tests it:** alternate 4K and 32K processes, record the first 32K run's per-kernel times, and compare with and without up-front reservation and cached scratch.
    - **Until it's explained:** benchmark campaigns run one discarded 32K primer before each 32K block.
  - **Diagnostic: the 32K two-state flip (Phase 2a W5, 2026-12-12).**
    - **The finding:** at 32K, generation flipped from run to run between about 40 and 42.4 tok/s, in both arms of a paired check and over two runs. The flip is machine-wide, not tied to the code under test. The per-experiment canary rejected 24 runs but didn't track the state reliably.
    - **May share a cause** with the reload spread and the transition effect above. These diagnostics record which state each 32K process is in.
    - **Phase 3's 32K baseline waits for its cause** (decision of 2026-12-12).
- **Closed 2026-12-13** (gate record in the phase table; evidence in `phase2b/gate-evidence-2b-2026-12-12.md`). Outcomes of the diagnostics:
  - **The 32K two-state flip is a GPU clock state, not the engine.**
    - The host gap stayed at 1.11–1.18 ms in every state; GPU time and the canary moved.
    - Display on costs 2.3%. Background load moves display-off runs faster and display-on runs slower.
    - Power and thermal are excluded.
  - **Reload spread:** with the sampler's scratch cached, generate()'s spread over 5 consecutive 32K reloads fell to 0.24%, against a median of 0.73% for 0.2.0. decode() didn't change (0.74%).
  - **The transition effect didn't appear on the 2b head** (one instance): the first 32K run after five 4K runs went 41.48 tok/s, against 41.59–41.69 for the measured runs.
  - **The depth curve isn't a line:** C2.4's KV read rate rises from 203 GB/s at 1K to 435 GB/s at 32K.
    - From Phase 3 on, the criterion is each depth within 2% of a fixed non-attention cost plus attention's measured time (a post-hoc change, 2026-12-13).
    - The 16K miss came from slow-step bursts, a GPU clock transient mostly in the first seconds of decode after a long prefill. Burst positions are random, and every kernel slows 1.2–1.8×.
- **Out:** any change to summation order; speculative logic; the batch scheduler; grammar.
- **Exit gate:**
  - **Bits:** byte-identical to 2a's capture at 4K and 32K, for 1–16 rows, including the multi-row head, in default and fast exact mode alike.
  - **KV:**
    - an idle engine reserves no more than its initial pools;
    - under a 100 GB ceiling, 150 sessions at 4K and 20 at 32K allocate;
    - past the ceiling the engine returns a typed refusal;
    - logits are bit-identical across a growth event, in default and fast exact mode;
    - replay across a growth event: the recorded steps that bind the old pools are invalidated, and the output equals a run without growth;
    - the growth pause is measured and reported at 32K and 128K;
    - a forked sequence's logits equal the same tokens prefilled unforked, bit-identical, in both modes, at C2.4 and C2.5 lengths.
  - **Long-context stability (moved from Phase 1, restated 2026-12-09):**
    - measured through `generate()`, Phase 3's figure of record: the median of N cooled 32K processes reproduces across two independent sets of N, with N and the tolerance sized for about a 5% false-failure rate at the spread measured then (today's spread: about 12 processes at 1%, or 5 at 1.6%);
    - decode at every depth from 1K to 32K lies within 2% of a smooth fit;
    - the 32K reload spread is recorded before and after scratch allocation is removed.
  - **Forks:** forks without explicit seeds draw different tokens, and the same explicit seed gives identical output.
  - **Allocation:** a counter test shows zero allocations per decode step.
- **Risks:**
  - **The variation may outlive scratch allocation.** If the spread stays after allocation-free decode, the medians-across-sets criterion still holds as a measurement standard, but the cause stays open.
  - **Growth pauses:** each growth copies the pools layer by layer. Geometric growth and up-front reservation keep growth rare, and the gate reports the pause.
- **Size (relative):** M.

### Phase 3: Decode efficiency to parity (order-preserving only)

- **Goal:** Reach MLX's decode efficiency without changing a bit (2026-12-11; llama.cpp parity is an intermediate checkpoint).
- **Depends on:** 2b (2a's frozen capture and kernels, 2b's multi-row head).
- **Baseline:** decode through `generate()` (Phase 2a W5), on the 2b head (2026-12-13, display off, 5 runs each): 4K wall 15.39 ms per token, GPU 14.16 ms, host gap 1.23 ms; 32K wall 24.01 ms, GPU 22.74 ms, gap 1.26 ms. The 32K flip that held this figure back is explained (Phase 2b).
- **Timing protocol for every gate, MLX included (2026-12-13):** display off, and A/B arms interleaved in the same window. Fusions are ranked by unprofiled A/B runs, because the per-dispatch profile misstates small kernels.
- **In,** ranked by expected gain (appendix; estimates overlap):
  1. A fused attention-input kernel: norm prologue, q|k|v, rope and paged KV write in 1 launch instead of 7 (≈1.3–2.0 ms per step).
  2. o projection and vocab head on the packed uint4 form (≈0.7 ms).
  3. FFN and final norms folded into the GEMV prologues, reproducing the 256-thread `DG_GROUP_REDUCE` and the FP16 rounding (≈0.35–0.45 ms).
  4. uint4 loads in `gemm_q4k_kv`.
  5. A concurrent dispatch encoder with buffer barriers in DynamisGPU, after a launch-cost probe (≈0.2–0.7 ms).
  6. Command replay (`GpuRecording`) for the decode step.
  7. A repacked-weight cache keyed by GGUF SHA-256 and kernel version, for load time. When implemented, exercise a valid hit, a stale entry and damaged data. Verify that EI rejects or rebuilds invalid entries and independently validates the selected artifact. Cupping's report identifies the source GGUF bytes. Barista B9 checks current eligibility before a warm load or resident reuse.

  Every kernel takes shapes as parameters (amendment F). The 8B fused kernels become specializations the planner selects.

  **Fused-kernel rule (2026-12-09).** Every fused kernel declares its rounding points: where it rounds to FP16, or to 2a's chosen intermediate precision. Those points must match the unfused graph. Each fused kernel also has a byte-equality test against the unfused composition, following the existing `fusedFfnMatchesDependentSkinnyWithRoundedUp` pattern.
- **Observability slice (added 2026-12-13; size S):** after the gate work, and not on its critical path. It extends Phase 1's observability API (time to first token, inter-token latency, `profile()`, KV high-water).
  - **JFR events:** prefill, decode step, sampler, KV growth, admission.
  - **Per step:** wall time, GPU time (command-buffer timestamps) and host gap, with a slow-step flag (> 105% of a rolling median).
  - **Per request:** time to first token, prompt tok/s, inter-token latency p50/p95/p99, tokens, stop reason.
  - **Efficiency:** achieved bandwidth and % of the memory floor.
  - **KV:** pages admitted, used and free; growth events and their pause; refusals.
  - **A metrics snapshot record,** with no new dependencies. Users bridge it to Prometheus or OpenTelemetry themselves.
  - **A reproducibility receipt per request:** contract version, numeric mode, kernel bundle hash, model hash, seed, sampler settings.
  - **Rules:**
    - **Observability must not change any bit.** Gate: the four frozen captures stay byte-identical with metrics on.
    - **Overhead with metrics on is < 0.5% of a 4K step,** measured.
    - **Per-kernel profiling stays a diagnostic,** off by default.
- **Out:**
  - any change in reduction order (8–16 lanes per row moved to Phase 2a);
  - new models;
  - batching.
- **Exit gate** (reconciled with the Phase 3 gate checklist; the maintainer, 2026-12-14):
  - **Bits:** outputs byte-identical to the four frozen captures (4K and 32K, default and fast-exact modes). Bit-identity for 1–16 rows is rerun on the integrated build: 2b's PackedRowsHardwareTest, plus the fork and append gates where cheap.
  - **Shape parameters:** each specialization is byte-equal to its generic kernel on 8B shapes. The 1B, 3B and 70B shapes are a conformance-only gate item: synthetic weights at those shapes, fast routes and their fallbacks, both numeric modes, run between timing windows.
  - **Speed:** the registered qualification decides it, under the pre-registered method and protocol (llama.cpp and MLX in the same session, fresh process per run, N = 15 per engine per depth). Phase 3 closes at the highest tier reached:

    | Depth | Tier 1 | Tier 2 | Tier 3 |
    |---|---|---|---|
    | 4K | 82 tok/s | 78 | 75 |
    | 32K (the same % of floor) | 47.5 tok/s (85%) | 45.3 (81%) | 43.4 (77.6%) |

    - If tier 1 isn't reached at either depth, MLX parity is carried forward as a named target with its candidate list.
    - The fast-exact mode stays within 15% of default on decode (D8), measured in the same qualification.
    - The earlier speed lines (≥ 82 / ≥ 47.5 at ≥ 85% of floor; the llama.cpp checkpoint ≥ 78 / ≥ 45; the ≥ 75 fallback) are superseded by this table.
  - **Launches:** reported, not a gate item. About 8 dispatches per layer today; after pipelining, each launch costs about 2–4 µs.
  - **Load:** a warm load (a fresh process) is measured at the gate against ≤ 3 s. If it misses, it is carried forward to the post-gate load item: first a parallel repack, then the repacked-weight cache (In item 7). The precompiled-shader item stays on the roadmap for its own reasons.
- **Risks:**
  - **The speed bar may still be missed.** With lanes per row moved into 2a, there's no structural cap, but the appendix's estimates overlap. The written fallback applies.
  - **Concurrent encoders** need new DynamisGPU API (a 2.x minor release) and careful hazard tracking.
  - **Compiler variance:** the Metal compiler can change between macOS updates, which is why run metadata records the OS build.
- **Size (relative):** M–L.
- **Anchor (2026-12-10, refined in the W2 review):** decided by per-kernel comparisons where the engines expose them (Q4_K GEMV at k = 4096 and 14336; dispatches per token), not by end-to-end % of floor on a hybrid model. Phase 3 doesn't wait on Magnitude's upstream: the default is llama.cpp, re-evaluated if Magnitude's announced Apple Silicon decode lands. **Result (2026-12-11): MLX.** On Part B's primary cell (Llama 3.0 8B Q4_K_M, 4K), MLX reaches 86.1% of its floor, Magnitude 81.7% and llama.cpp 80.9%. MLX's 4096×4096 GEMV runs at 432 GB/s as a dependent chain, against our ~250. Take MLX's kernel structure, not its dequantization; Magnitude is the fusion reference.
- **Order (2026-12-11), from the 4K decode budget:**
  1. Q/K/V/O: a fused QKV GEMV and an MLX-structured small-shape GEMV (target about 450 GB/s; about 250 today).
     - **Made precise by D9 (2026-12-11):** the GEMV is one fixed-order 1-row kernel (C2.1), anchored on MLX `qmv_fast`'s structure and brought to its level (about 440–470 GB/s at 1 row). It serves single-stream decode in both modes. Today's SKINNY is 1.61–1.79× behind `qmv_fast` at q/o, up/gate and down alike, so the FFN shapes gain from the same kernel.
  2. Norms + RoPE: the norm folded into the next GEMV and RoPE into the QKV output, with C2.3's rounding.
  3. Attention's in-engine gap: an Instruments profile per dispatch.
- **Pre-work (W2 review):** settle the in-engine attention overhead (+59% at 4K, +13% at 32K over standalone) with three checks: a dependent-chain standalone timing, a 4K engine step with attention skipped, and a standalone loop rotating through 32 layers' KV. **Done (overnight 2026-12-11):** chaining changes nothing, and cold KV adds about 8 µs at 4K. The engine still spends about 25 µs/layer (4K) and 51 µs/layer (32K) more than standalone C2.4 rotating and chained, a gap that grows with depth. Attention + KV write is 2.14 ms/token at 4K (14%) and 10.51 ms at 32K (45%).

### Phase 4: Speculative I, prompt-lookup drafter

- **Goal:** Faster decode on work grounded in the input (edits, code, summaries that quote, agent tool output), with output byte-identical to plain decode.
- **Depends on:** 2b. It needs batch-invariant verify rows, the multi-row head, the Gumbel-max sampler and attention for 1–16 query rows. It doesn't need Phase 3.
- **Status (2026-12-29):** open. The phase record has no start or gate, and no Phase 4 qualification run exists. The groundwork port ([`p4/groundwork-port`](https://github.com/ljramones/ExpressoInference/tree/p4/groundwork-port) at `b2afabd`) is unmerged; SPA-0 and SPA-1 tested it.
  - **Registration:** the maintainer's *Phase 4 registration, consolidated* of 2026-12-15, made before any Phase 4 data (SHA-256 `d6980957f3941e6d14fe2ef68be5f76ed5056f0148ee141de760bd7409b2bad6`; [sources](research/ei-irx.md#sources)), registers gates A1–A6, the recorded measurements, the drafter configuration and the order rules.
  - **Gate decisions (adopted 2026-12-29, after independent review; prospective):** A5 and A6 restored to the exit gate, the Bits gate strengthened, and the EI-IRX work below. They apply to qualification runs not yet made, and no earlier result is reclassified. [Registration-to-gate comparison](research/ei-irx.md#phase-4-gate-decisions)
  - **What each item is:** *adopted requirements* are the exit gate below; *unexecuted tests* are every Phase 4 gate test, none of which has run; *unimplemented capabilities* are the adaptive drafting policy and its explicit off switch. The registered 1,000-prompt corpus is not yet built.
- **In:**
  - **Drafter:** n-gram lookup over the prompt and the generated tokens, with no weight reads.
  - **Verify:** append k+1 ≤ 16 rows through Phase 2a's rows and 2b's multi-row head.
  - **Accept and rollback:** on-device accept, KV rollback via `truncate`, and an adaptive draft width with an off switch when acceptance is low. The adaptive width and the off switch are not implemented yet (the pending deliverable below).
  - **Sampled decoding:** accept while each draft token equals the token the Gumbel-max sampler draws from the target logits. For a deterministic drafter such as prompt lookup, this accepts with the same probability as rejection sampling, and the output equals plain sampled decode.
  - **Corpora:** public workload sets, pinned by SHA-256 before any measurement: one grounded in the input, one with no matches.
  - **Multi-row attention traffic (2026-12-10):** defined and measured here (retired from W2): bytes read per verify pass against 1–16 rows.
  - **GEMV path (D9 as amended, 2026-12-11):** verify runs on the fixed-order scalar path, so no-match steps are plain single-row decode. The ≥ 0.98× no-match gate holds, and speculation on or off gives identical bits in default mode too.
    - **Measured:** both paths, scalar and the matrix-unit kernel, by hit rate on the target workloads; scalar is the starting assumption.
    - **Cost:** hits cost more than they would on matrix units (the maintainer: the scalar ceiling is about 2.2× at 8 rows), but they never cost the misses.
- **Out:** model drafters (Phase 9); tree speculation.
- **Pending deliverable before A5: the adaptive drafting policy and an explicit off switch** (not implemented; the port has neither):
  - The registration's design requirement stands: start at k = 1, widen only on acceptance, collapse to narrow on the first rejection. The policy's inputs, width steps, off threshold and any probing after it turns off are frozen before the A5 timing.
  - Fixed-width verification is qualified first. Without the policy, A5 remains open.
  - Turning speculation off at 32K doesn't waive the fixed-width verify-cost requirement. A fallback that changes acceptance needs its own A6 decision.
- **EI-IRX work in Phase 4 (decided 2026-12-29; planned, not authorized to run):** [assessment plan](research/ei-irx.md)
  - **First future diagnostic, [EI-IRX-3](research/ei-irx.md#ei-irx-3-batch-invariant-speculative-verification):** k = 4, DEFAULT, one preselected 4K and one preselected 32K checkpoint. The arms are ordinary decode, ordinary repeat, unrejected verification, a span-matched control, and forced rejection with repair, all at a matching prefix and position. It records the measured acceptance events, the window rows and the post-window state. SPA-1's R1 unwritten-row case is a required negative control. The arms carry descriptive names so that they are not confused with registration items A1–A6.
  - **Reference and candidate:** released 0.3.0 with its pinned released dependencies is the reference, and it first reproduces the four frozen captures. The groundwork port is the candidate only after its exact source, artifact and dependency provenance is established, including the DynamisMLKernels SNAPSHOT discrepancy ([SPA-1](research/shared-reads.md#spa-1-five-row-skinny)). An ordinary speculation-off control on that same candidate stack must match the released baseline before any difference is attributed to verification. Until then, integrated verification is blocked. A release-only projection probe cannot qualify the port.
  - **Audits before performance sign-off, [EI-IRX-2](research/ei-irx.md#ei-irx-2-submission-and-synchronization-audit) and [EI-IRX-1](research/ei-irx.md#ei-irx-1-memory-traffic-and-materialization-audit):** submission and wait counts, and the memory inventory, after the initial correctness probe. Each needs a reviewed disposition before Phase 4 performance sign-off: a supported negative finding, or an owned and costed finding with an explicit decision. An inconclusive or missing assessment remains open. Neither by itself requires an optimization or blocks correctness work. The [materiality](research/ei-irx.md#materiality) rules are frozen before any candidate comparison.
  - **Host admission:** timing and every hardware diagnostic, scored or not, follow the [host admission](research/ei-irx.md#host-admission) rules. A vetoed run supplies no timing evidence. These decisions grant no diagnostic or timing authority.
  - **R5 projections:** adopted only after the matched R4/R5 five-row comparison with attention fixed ([SPA-1](research/shared-reads.md#spa-1-five-row-skinny)). R5 and R8 correctness carries no speed claim.
  - **Shared-read attention (SPA-2), conditional:** qualified separately only if the 32K verify-cost gate fails with per-row C2.4 after EI-IRX-3's bits pass. Each row keeps its own C2.4 arithmetic and causal order; split-and-merge stays unqualified.
  - **Effect on exit:**
    - a Bits failure blocks exact-mode exit, whatever the speed;
    - A5 stays open until the adaptive policy exists and passes;
    - EI-IRX-1 or EI-IRX-2 without a reviewed disposition holds performance sign-off, not the correctness gates;
    - integrated verification stays blocked until the candidate's provenance is established;
    - SPA-2 matters only if its condition arises, and EI-IRX-4 does not affect Phase 4.
- **Exit gate** (registered 2026-12-15; Bits strengthened and A5 and A6 restored on 2026-12-29; none tested):
  - **Bits (A1):** greedy and sampled output are byte-identical to plain decode on the 4K/32K fixtures and a 1,000-prompt corpus. Strengthened on 2026-12-29 ([exactness rules](research/ei-irx.md#exactness-rules)):
    - **Reference:** ordinary deterministic single-token execution with speculation off, for each numeric mode, at the same model, fixture, prefix, position and mode.
    - **Greedy:** every finite FP32 logit of the full vector (also where the winner is unchanged), the emitted IDs, and the logically committed KV contents and positions are bitwise equal. A non-finite value fails. Committed state is compared in a canonical logical order; unused capacity, uncommitted scratch and physical addresses are excluded. State that cannot be read is reported as unverified and doesn't pass.
    - **Sampled:** against ordinary sampled decoding under identical seeds, draw streams, sampling settings and prefixes: identical draws and sampled outputs, matching committed state, and equal per-step logits at the same prefix. Greedy and sampled controls stay distinct.
    - **Lifecycle:** rollback, truncation, reuse and the decoding that follows, including a later request after a rejection.
    - **Coverage:** widths 1–16; DEFAULT and FAST_EXACT, each against its own reference; every rejection boundary; the 4K/32K fixtures and the registered 1,000-prompt corpus. Case membership and denominators are fixed before execution. A missing comparison cannot pass, and a diagnostic subset cannot close the gate.
    - **Verdicts:** reference equality, repeatability and performance are recorded separately.
  - **Verify cost (A2):** ≤ 1.1× a decode step for k ≤ 4 at 4K and 32K, with the cost curve up to k = 15 published. Turning speculation off at 32K doesn't waive it. Millisecond budgets derived from historical decode rates are illustrative only.
  - **Prefill and drafting (A3):** prefill unchanged (±1%, using the 32K protocol), and drafting reads no weights.
  - **Speedup (A4):** ≥ 1.6× on the input-grounded corpus and ≥ 0.98× on the no-match corpus. No-match produces no useful draft to verify.
  - **Immediate rejection (A5; restored 2026-12-29):** with adaptive drafting on, throughput ≥ 0.98× matched speculation-off throughput on the immediate-rejection workload, at each of 4K and 32K. Immediate rejection exercises a proposed draft rejected at its first position, and its threshold is kept separate from no-match. The run must show actual draft attempts, rejections, width adaptation and disabling decisions, so a permanently disabled drafter cannot pass vacuously.
  - **Amendments (A6; restored 2026-12-29):** every gate amendment keeps the downside test (throughput ≥ 0.98× on a corpus where drafts are proposed and mostly rejected, adaptive drafting on) and needs the maintainer's approval before the qualification. It records its version, reason, approver, date and the affected runs. Prior results are never reclassified retroactively.
  - The registration's corpora and workloads (pinned before any timing), its recorded measurements and its order rules stand.
- **Risks:**
  - **Verify cost grows with k:** past about 5–9 rows a SKINNY pass becomes compute-bound, so long drafts cost more than one step. The adaptive width uses the measured curve.
  - **Multi-row attention (recorded 2026-12-10):** at 32K, 8-row C2.4 attention takes 4.1× one row, and llama.cpp's structure does too. The ≤ 1.1× verify-cost gate needs either a new shared-read multi-row kernel or adaptive drafting that turns off at long context.
    - The kernel is SPA-2, conditional on EI-IRX-3 (above).
    - Adaptive drafting that turns off at long context protects throughput but doesn't waive the verify-cost gate (2026-12-29). A fallback that changes acceptance needs its own A6 decision, approved before the run.
  - **Corpus dependence:** speedup depends heavily on the corpus, so pinning it before measuring keeps the gate honest.
- **Size (relative):** M.

### Phase 5: General llama

- **Goal:** Any llama-architecture GGUF with a BPE tokenizer, in Q4_K, Q5_K, Q6_K, Q8_0 or BF16, runs on any Apple Silicon. Any other file is refused with the missing features named.
- **Depends on:**
  - 1 (pinned oracle for `qualify`);
  - 2a (shape-parametric attention) and 2b;
  - 3 (shape-parametric kernels).
- **In** (the addendum's generalization design):
  - **Model spec** built from GGUF metadata, tensor presence and a per-architecture table: rope layout, activation, embedding scale, softcapping, parallel or serial residuals.
  - **Strict binder:** every key and tensor is either used or explicitly ignored; otherwise the file is refused with the features named.
  - **Graph assembled from block operations,** replacing the hand-wired 8B `MetalGraph`.
  - **Formats** plugged into shared Slang GEMV/GEMM skeletons that fix the summation order. Q8_0, Q5_K and BF16 are new.
  - **Tokenizer** from `tokenizer.ggml.model` and `tokenizer.ggml.pre` (BPE pre-tokenizer variants), plus a Jinja chat-template engine.
  - **`qualify <gguf>`:** runs the llama.cpp oracle and the KL/top-5 gates, then writes a record with the model's state: qualified, structurally supported or refused.
  - **Device gate (decision 6):** any Apple Silicon; tuned profiles optional.
    - **Minimum OS:** the engine refuses to start below macOS 15, with a typed error naming the required and found versions. There is no degraded mode.
    - **`qualify` records** include the macOS version and build.
  - **Tied embeddings,** and streaming repack for 70B.
  - **A small shared module** holds the spec, binder and tables, used by both NNJava and the engine. It lives in DynamisMLKernels (follow-up answer 2).
  - **Phase 5b-2 runs with this phase (2026-12-14):** the chat renderer above is exposed as public API for Barista, with the exact prompt length. Model inspection is in Phase 5b-1.
  - **Qualification set:**
    - Llama 3.2 1B and 3B;
    - Llama 3.1 8B in Q4_K_M, Q5_K_M, Q6_K and Q8_0;
    - Llama 3.1 70B in Q4_K_M;
    - SmolLM2-135M (NNJava's pinned model), plus BF16 at 1B.
- **Out:**
  - llama-architecture files with SentencePiece tokenizers (Llama 2, Mistral): structurally supported, refused for the tokenizer until Phase 6;
  - other families, MoE and vision.
- **Exit gate:**
  - **Qualification:** every model in the set has a `qualify` record covering:
    - the llama.cpp gates at 4K and 32K (or the model's maximum context);
    - tokenizer parity;
    - chat-template parity with the pinned llama.cpp renderer.
  - **Bits:** the assembled 8B Q4_K_M graph is byte-identical to the Phase 3 capture.
  - **Refusals:** a negative set (unknown keys, extra tensors, unsupported quantization or architecture) is refused with the features named, and nothing is silently ignored.
  - **Speed:**
    - decode ≥ 80% of floor at 4K for each qualified model (70B: ≥ ≈9.8 tok/s);
    - 70B loads cold in ≤ 60 s.
  - **Device gate:** with the device-name check removed, the portable profile passes every gate on this M4 Max.
  - **Minimum OS:** opening a model below macOS 15 fails with a typed error. A test covers this by simulating the OS version check, since only this macOS 27 machine is available. The `qualify` record states the OS version and build.
  - **Shared binder:** NNJava's GGUF Llama path loads through it, and NNJava's suites pass.
  - **Open decision at this gate (2026-12-13): the quantized KV cache's timing.** Keep it after Phase 7, or move it ahead of Phases 6 and 7 if long context is a priority. Inputs: the 32K %-of-floor after Phase 3, and SealKV's Apple measurements (encode cost, in-loop reconstruction cost). See "Long context: quantized KV cache".
- **Risks:**
  - **One test machine:** only this Mac is available, so "any Apple Silicon" is proven by forcing the portable profile here (question 3).
  - **Jinja coverage:** real chat templates use loops, namespaces and filters. A subset engine needs a corpus of real templates as tests.
  - **Byte identity on the 8B:** the assembled graph must reproduce today's fused-kernel selection exactly.
  - **Java heap:** 70B repack memory.
- **Size (relative):** L.

### Phase 5x shared tokenizer

The December 16 design assigns tokenization to Burr (now BurrToken) and the model-facing adapter to EI. Phase 5b-1 requires both the finished Phase 4 path and qualified 5x. Phase 5b-2 remains EI's responsibility for template selection, rendering and exact prompt length. Barista streams only committed tokens and consumes the engine's receipts. The server and the chat renderer have separate gates.

The candidate preserves the public encode/decode methods. EI checks the GGUF, prepares the prompt, verifies the pinned library version and definition, then passes the checked IDs to prefill. Record the historical GGUF tokenizer digest (metadata in file order, excluding the chat template) separately from the library version, definition schema and definition digest. Receipt compatibility also depends on the model and numerical mode. Incremental encoding and canonical boundaries belong to the tokenizer library. EI qualifies their effect on prefix reuse. [Tokenizer handoff at Burr T3](https://github.com/ljramones/Burr/blob/v0.1.0/docs/roadmap/EI-5x-handoff.md)

| Gate | Recorded evidence and remaining release decision |
|---|---|
| A · IDs at prefill | An independent run against released EI 0.3.0 reconstructed the source text with BOS 128000. All 4,224 and 32,896 IDs matched the frozen ledgers, including the 128-token continuations. A planted mismatch at 32,767 was found. GGUF tokenizer SHA-256 was `e7d3803fd25fa8be6864f6407213a6769df77c3811dca9731b57ee2efb0104e5`. |
| B · Independent oracle | The adapter was checked against llama.cpp (2,660 encodes, 5,320 decodes) and the Burr conformance suite. A separate differential fuzz comparison to 0.3.0 recorded zero differences in 2,682,288 comparisons. |
| C · Frozen captures | On staged Burr 0.1.0 bytes and the candidate engine, all 28 files matched across the four 4K/32K × default/fast-exact captures. Release acceptance requires the actual packaged engine to pass on verified published bytes. That receipt is outstanding in the release record. |
| D · Identity | The candidate checks the loaded version and definition before execution. Historical schema `burr.llama31-bpe.v1` and definition digest beginning `18dce9a1` identify the library representation. |
| E · Refusal and timing | Wrong-ID tests stopped before model open, prefill or execution. The closeout conditions also require a separately approved CPU timing method and recorded protocol-v2 timing. A method draft is available. No release-build timing receipt was located. |

Local release candidate `80cd27f01c7a` specifies Burr 0.1.0, DynamisMLKernels 0.2.1 and DynamisGPU 2.1.0. The maintainer's approval was conditional on artifact equality, release-build capture and refusal checks, and timing. The published EI release at this review is 0.3.0. The four ordinary captures and contract v2 continue to define the exact-mode reference. [0.3.0 release](https://github.com/ljramones/ExpressoInference/releases/tag/v0.3.0)

### Phase 5b-1: Engine API for Barista, current Llama model (2026-12-14; replaces the minimal server)

- **Ownership (the maintainer, 2026-12-14):**
  - **Barista** (its B3): the HTTP server, the CLI and the OpenAI-compatible API, plus model management and service-level scheduling.
  - **The engine:** execution, numerical correctness, tokenization, sampling and physical resources (KV pages, GPU buffers, sessions). The engine renders chat templates (Phase 5b-2); Barista has no renderer.
  - Requirements and gaps: Barista's `docs/engine-compatibility.md`.
- **Shared Mac:** Barista's hardware runs on this Mac take the same benchmark lock as the engine's, and never run during an engine timing window.
- **Goal:** the capabilities Barista needs, for the current Llama model, without changing a bit.
- **Depends on:**
  - 3 and 4 (pipelined decode and the speculative path in their final form);
  - qualified 5x (shared tokenizer identity and its release-specific checks);
  - 2b (admission with typed refusals: `admit(int)` and typed page refusal, released publicly here; the device sampler, C2.7);
  - Phase 3's observability slice (the base of the receipt) and its sampler fix (a slot is reused only after DynamisGPU retires its submission).
- **In** (the numbers refer to Barista's requirements):
  - **Incremental generation (3).** Committed tokens are delivered in order through a callback or an iterator.
    - Nothing speculative is ever delivered: Phase 4's drafts appear only after acceptance.
    - Text is stop-safe. Split UTF-8 and possible stop-string prefixes are held back until settled, and a stop string is never emitted.
    - A slow consumer slows delivery only. It never changes the GPU work or the tokens.
  - **Cooperative cancellation (4).** Cancellation takes effect at a step boundary and reuses the stop-token path: the ahead step is discarded and its KV truncated. The session is then byte-identical to an unpipelined run stopped at the same point. During prefill, it is observed between chunks.
  - **Finish reason, token counts and the reproducibility receipt (5).** The receipt is produced for every generation, whether or not metrics are on (the maintainer, 2026-12-14).
    - Finish reason: end token, stop string, length or cancelled. Counts: input and output tokens.
    - The receipt holds:
      - the engine and contract versions, and the numeric mode;
      - the kernel bundle (DynamisMLKernels version and shader manifest digest) and the DynamisGPU version;
      - the model, tokenizer and chat-template digests, and digests of the prompt and output tokens (for verification; the receipt does not carry the tokens);
      - the effective sampling settings after defaults;
      - execution details: capacity, prefill chunking, pipelining, the settings that select the fast routes (DMK version, shader manifest, `dynamismlkernels.*` switches), the device fingerprint, and the macOS version and build. Per-dispatch kernel-route names come later, through a small DMK query API.
  - **Inspection and memory estimate (1).** A public API reports weights, KV per position, scratch and peak memory without opening the GPU.
  - **Confirmed release (6).** Closing a session, after completion, an error or cancellation, returns once its GPU work has retired and its pages are back in the pool.
  - **Capability and version discovery (7).** A typed `capabilities()` names the engine and contract versions and which of the features above are present. Barista no longer needs `javap`.
  - **Release:** ships in the first engine release after this gate. Barista's recheck order runs on it: direct reference, raw service parity, streaming and cancellation, frozen captures, the matched performance campaign.
- **Out:**
  - Barista's B3: the HTTP server, the CLI, the OpenAI-compatible API, model management and service-level scheduling.
  - Phase 5: other models and chat rendering (5b-2).
  - Phase 7: batching.
- **Exit gate:**
  - **Bits:** incremental output equals `generate()`'s tokens, bit for bit, in both numeric modes. The four frozen captures are unchanged.
  - **Cancellation:** at several prefill and decode points, it leaks no pages (`kvUsage` back to baseline), and the session is byte-identical to an unpipelined run stopped at the same point.
  - **Committed text:** the concatenated segments equal the final decoded text, byte for byte. Tests cover split UTF-8, stop strings across segments, and a stalled consumer.
  - **Receipt:** replaying from the receipt plus the original input reproduces the tokens bit for bit, and the prompt digest verifies the input (this matches Barista's design).
  - **Inspection:** the peak estimate is never below the measured peak at 4K and 32K in either numeric mode. Inspection opens no GPU resources.
  - **Release and discovery:** after completion, error and cancellation, the page count returns to baseline. `capabilities()` reports exactly the features present.
- **Size (relative):** S.

### Phase 5b-2: Chat rendering for Barista (with Phase 5; 2026-12-14)

- **Goal:** chat-template rendering from GGUF metadata, and the exact prompt length, exposed as public API for Barista. Barista has no renderer.
- **Depends on:** 5 (the Jinja engine and tokenizer from GGUF metadata). It runs with Phase 5.
- **In:** a public renderer. It takes messages (roles, content, generation prompt on or off) and returns the exact input token IDs, their count and the rendered text. It reports the template's digest and the renderer's version.
- **Exit gate:** for every model in Phase 5's set and a corpus of real conversations:
  - the token IDs equal the pinned llama.cpp renderer's;
  - the reported prompt length equals the number of IDs;
  - the template digest matches the GGUF's template string.
- **Integrated selection test (Barista B3/B9, Cupping S2).** Use a reviewed default and an unreviewed named template in one GGUF. Cupping reports both. Have Barista request the approved template explicitly and withhold the unauthorized use. Demonstrate which exact template EI evaluates and that restricted renderer operations are enforced, including a negative test for a prohibited operation on an inert fixture. Record the selected digest, renderer version, exact IDs and count. Equal prompt IDs alone leave selection and restrictions unproven. Withhold the affected service capability when either property cannot be verified.
- **Size (relative):** S, within Phase 5.

### Phase 6: Families, Qwen3 dense and Gemma 3

For each family here and in Phases 10–12, give Barista and Cupping the actual tensor types, templates and package layout used in qualification. Before Barista advertises a use, compare those inputs with Cupping's tested matrix and extend any GGUF checks required by policy. Cupping S8 separately evaluates a second container format.

- **Carried from W3 (2026-12-10):** measure C2.5 prefill at head dimension 256 (Gemma 3). Every W3 cell was head dimension 128; D 256 is conformance-tested but its speed is unmeasured.

- **Goal:** Two more dense families through Phase 5's machinery, mostly as table entries and block operations (decision 4).
- **Depends on:** 5.
- **In:**
  - **Qwen3 dense:**
    - QK-norm and the NEOX rope layout;
    - H·HD ≠ D;
    - the Qwen2 BPE pre-tokenizer;
    - tied embeddings at the small sizes;
    - the ChatML template.
  - **Gemma 3 (text):**
    - the SentencePiece tokenizer;
    - GeGLU, embedding scale √D, norms before and after each block, and QK-norm;
    - interleaved sliding-window layers through Phase 2a's key window, with separate local and global rope bases;
    - a 262K-vocabulary head.
  - **Mistral 7B** (llama architecture, SentencePiece) qualifies as a by-product once the tokenizer lands.
  - **Qualification set:** Qwen3 0.6B, 4B, 8B and 14B; Gemma 3 1B, 4B and 12B (text weights).
- **Out:** vision towers; Qwen3 MoE (Phase 10); bounding sliding-window KV to the window, unless memory measurements call for it.
- **Exit gate:**
  - `qualify` records pass for the set at 4K and 32K;
  - tokenizer parity, including SentencePiece byte fallback;
  - every earlier capture unchanged;
  - decode ≥ 80% of floor.
- **Risks:**
  - **Gemma's conventions** for attention scale and norm weights are easy to get subtly wrong. The oracle gates catch it, but debugging costs time.
  - **Gemma's 262K-vocab head** is about twice the head bytes, which raises Phase 8's mask cost.
- **Size (relative):** M–L.

### Phase 7: Batched decode across sessions

For shared-read comparisons, keep immutable prefix hits, query-dependent retrieval and actual tile reuse as separate measurements. [Serving and admission](research/shared-reads.md#phase-7-serving) · [KVR controls](research/kv-retrieval.md) · [Cross-request exactness](research/ei-irx.md#phase-7-cross-request-exactness-and-shared-reads)

- **Recorded (2026-12-11): GEMM selection above 16 tokens per pass.** Above 16 tokens, the GEMM path is chosen by the whole packed pass's row count (SKINNY up to 16; TILED, or FP16 reconstruction in the default tier, above), so packed prompts aren't batch-invariant today: the engine's packed prompt ingestion is qualified by tolerance. Batching beyond 16 tokens per pass needs GEMM selection independent of the co-packed rows.

- **Recorded (2026-12-12): background pool allocation for KV growth.** 2b's growth pause comes mostly from the new pools' page zero-fill (~38 GB/s; first measurement 217 ms for 32K→64K, 845 ms for 128K→256K), not from the copy. 2b keeps the synchronous growth. Phase 7 allocates the next pools in the background once a cache passes ~75% full, so only the copy blocks a step (the maintainer).
- **Goal:** Higher aggregate throughput for concurrent agents (decision 1) without changing any session's bits.
- **Depends on:**
  - 2b (width, KV growth, device sampler);
  - 4 (verify rows share the width);
  - 5 (works for every qualified model);
  - 5b-1 (the engine API for Barista: batching keeps its incremental output, cancellation, receipts and release guarantees; Barista's service-level queue submits to the batching scheduler).
- **In:**
  - **Scheduler:** runs on the owner thread, with asynchronous submission so host and GPU overlap.
  - **Cross-session rows:** up to 16 per pass (sessions × verify rows ≤ 16), with per-session page tables and mixed depths in one attention dispatch.
  - **Wider loads:** split into 16-row passes, or use the TILED variant if Phase 2a's design chose it.
  - **Draft width in a shared budget:**
    - **The constraint:** speculation and batching share the 16-row width. With k = 4 drafts (5 rows each), only 3 sessions fit in one pass.
    - **Why it matters:** once several streams run, extra rows stop being free. MLX's batch 4 gives 2.34× single, not 4×.
    - **Policy:** the scheduler shrinks the draft width as active sessions rise, and turns drafting off at a session count set by measurement.
  - **Prefix caching (2026-12-13; was an optional prefix index):** KV for an identical prompt prefix is reused across requests.
    - **Determinism rule:** cold prefill (from position 0, so already aligned) and cache-hit resumption run in chunks at fixed absolute positions, multiples of 512 tokens, and cached KV blocks align to those boundaries. So a prefix's KV has the same bits whether it was computed alone, as part of a longer prompt, or reused from the cache.
    - **What the cache stores:** only full aligned blocks produced by prefill chunks. On a hit, the request resumes at the last 512 boundary at or before the prefix's end and recomputes the partial tail.
    - **Session appends are unchanged:** they keep chunking from their own first token, as today. No contract version changes.
    - **Limitation:** KV produced by decode (one-row passes, such as an earlier response) isn't eligible for reuse, because cold prefill computes those positions in larger passes and, under Phase 2a's prefill contract, a token's KV bits depend on its history and the prefill chunking.
    - **Who it serves:** in-process agents keep their sessions and don't re-send transcripts, so the cache mainly serves unrelated sessions that share long prompts.
  - **Cross-request exactness and shared reads (proposed 2026-12-29; SPA-3 and [EI-IRX](research/ei-irx.md#phase-7-cross-request-exactness-and-shared-reads)):**
    - **Invariance and isolation:** reuse EI-IRX-3's arm design across sessions within the invariance width, and keep causal isolation between sessions.
    - **Sharing domain:** share prefix reads only inside one authorized sharing domain.
    - **Baselines and metrics:** keep three baselines separate: independent storage, shared immutable storage with independent reads, and genuinely shared reads. Measure per-request latency as well as aggregate throughput.
    - **Why sharing may help, and its limit:** sharing historical tiles can cut the logical K+V payload sharply on long common prefixes (arithmetic, not a measured gain). A split-and-merge reduction that alters C2.4's arithmetic order remains unqualified.
    - The exit gate is unchanged.
  - **Admission:** checked against the KV ceiling.
  - **Step-time cost model (TileKV, arXiv 2612.12029; 2026-12-09):**
    - **Model:** step time = a decode term a + b·C (C the cached-context tokens read), a row term, and an attention term. It counts cached-context reads, which dominate long-context steps.
    - **Fitting:** the coefficients are fitted from measured steps on each device and published with the scheduler.
    - **Admission:** appends (prefill-form rows over a long prefix) are admitted only while every decoding session stays within its latency target.
  - **Per session:** streaming and cancellation.
  - **Barista's queue** submits sessions to the engine's batching scheduler (the engine owns physical scheduling; Barista owns service-level scheduling). Barista B7 rechecks each pinned revision's eligibility and permitted sharing domain before service. Scanning stays outside batch execution. Phase 5b-1's API and its gates are unchanged.
  - **Observability (2026-12-13):** queue time, batch occupancy, preemptions, scheduler decisions and KV-cache usage, added to Phase 3's metrics snapshot and JFR events under the same rules (no bit changes; overhead measured).
  - **Chunked prefill (2026-12-11):** the scheduler interleaves prompt chunks with decode, so a long prompt doesn't stall the sessions already decoding.
  - **Vector path against matrix units (2026-12-09; restated by D9, 2026-12-11):**
    - **Measure** multi-row throughput on the vector (SKINNY) path for m = 1 to 16.
    - **The batching configuration runs the matrix-unit kernel** for every pass of 1–16 rows, single rows included (D9). It is inside default mode, deterministic and batch-invariant within the configuration; fast exact batching stays on the vector path.
    - **Known cost:** a batching server with one active request runs it at the matrix-unit kernel's single-row speed (MLX's is 1.39–1.61× its single-row kernel on the GEMVs). Choosing the batching configuration is a deployment decision.
- **Out:** multi-process serving. (The network API is Barista's; the engine API it uses is Phase 5b-1's.)
- **Exit gate:**
  - **Bits:** every session's tokens are byte-identical to its solo run in the same configuration, with and without prompt lookup.
  - **Throughput:** aggregate 4K decode ≥ 2.0× single at 4 sessions and ≥ 3.0× at 8. MLX reaches 2.3× at 4.
  - **Lookup never costs throughput:** aggregate throughput with prompt lookup on is never below lookup off, at 1, 2, 4 and 8 sessions.
  - **Prefix caching:**
    - a cache hit equals cold compute, bit for bit, in both numeric modes;
    - time to first token on a pinned multi-turn transcript is measured and published.
  - **Latency:** p95 inter-token latency ≤ 1.5× solo at 4 sessions.
  - **Cost model:** predicted against measured step time is published, including steps with an append admitted. With appends arriving, decoding sessions stay within their latency target.
  - **Vector path:** multi-row throughput for m = 1 to 16 is published. Any opt-in matrix-unit mode is off by default, and the default mode's bits are unchanged.
  - **Coverage:** works for every qualified model.
- **Risks:**
  - **Mixed depths:** attention over mixed depths must keep each row's partition order. The Phase 2a kernel is designed for this.
  - **Width cap:** the 16-row width caps one pass at 16 streams.
- **Size (relative):** M.

### Phase 8: Structured output

- **Goal:** Grammar-constrained decoding on Phase 2b's device masks.
- **Depends on:**
  - 2b (masks);
  - 4 and 7 (masks per verify row and per session).
- **In:**
  - **Grammars:** JSON Schema and GBNF compiled to token masks for each tokenizer family.
  - **Per-token update:** the mask updates incrementally after each token.
  - **Verify rows:** each row gets its own mask, with the grammar state advanced along the draft.
  - **Stops:** string stop sequences.
- **Exit gate:**
  - **Validity:** 100% schema-valid output on a pinned JSON Schema suite, for each tokenizer family.
  - **Mask cost:** ≤ 0.3 ms per token at 128K vocabulary and ≤ 0.5 ms at 262K.
  - **No side effects:** unconstrained decode is byte-identical and unchanged in speed.
  - **Composition:** works with prompt lookup and batching, byte-identical to solo runs in the same configuration.
- **Risks:**
  - **Token boundaries:** tokens and grammar must line up at token boundaries across three tokenizer families.
  - **Large vocabularies:** at 262K, mask computation on the host could dominate.
- **Size (relative):** M.

### Phase 9: Speculative II, Llama 3.2 1B drafter

- **Goal:** Speculation for open-ended chat, where prompt lookup finds little.
- **Depends on:**
  - 4 (verify path);
  - 5 (1B qualified);
  - 7 (the scheduler handles two models on one device).
- **In:**
  - **Residency:** two resident models on one device, sharing the KV ceiling.
  - **Drafter KV:** kept in step with the target, and rolled back on rejection.
  - **Draft width:** set from measured acceptance.
  - **Coupled drafting:**
    - **Mechanism:** the drafter samples with the same Gumbel noise, keyed on (seed, absolute position, token id), that the target's sampler uses.
    - **Bits:** every emitted token is still the target's draw, so output is byte-identical to decoding without drafts in the same configuration (the matrix-unit kernel, D9); in fast exact mode, to plain decode.
    - **Acceptance:** close to a sampled draft under rejection sampling when the two distributions are close. A greedy draft accepts only with the target's probability for its top token.
  - **Targets:** 8B and 70B.
  - **MTP heads (2026-12-11):** where a model ships multi-token-prediction heads, they are a drafter option alongside the 1B model.
- **Out:** tree speculation; training a drafter.
- **Exit gate:**
  - **Greedy:** output byte-identical to decoding without drafts in the same configuration (the matrix-unit kernel); in fast exact mode, byte-identical to plain decode.
  - **Sampled:** output byte-identical with coupled drafting. There is no rejection-sampling mode.
  - **Acceptance:** published at temperatures 0, 0.7 and 1.0, against the same drafter drafting greedily.
  - **Speedup:** ≥ 1.3× on 8B general chat (greedy), with the 70B speedup measured and published.
  - **Drafting cost:** only the drafter's own weight and KV reads.
- **Risks:**
  - **Acceptance rate:** a Q4 1B drafter may accept too few tokens on chat.
  - **Sampled decoding:** coupling recovers most, not all, of a sampled draft's acceptance. The bound applies only when the two distributions are close.
- **Size (relative):** M.

### Phase 10: MoE, Qwen3-30B-A3B then Mixtral

- **Goal:** Two MoE models that fit in memory (decision 4): Qwen3-30B-A3B (about 19 GB at Q4_K_M), then Mixtral 8×7B (about 26 GB).
- **Depends on:**
  - 6 (Qwen3 blocks, and SentencePiece for Mixtral);
  - 7 (expert rows within the width).
- **In:**
  - a router and top-k gating kernel with deterministic tie-breaking, tested with exact ties and near-ties ([invariant I3](research/ei-irx.md#invariants));
  - the existing grouped GEMM per expert;
  - expert-major weight layout;
  - at most 16 decode rows per expert per pass;
  - **residency independence, conditional ([EI-IRX-4](research/ei-irx.md#ei-irx-4-deterministic-expert-streaming-and-residency), proposed 2026-12-29):**
    - **When it applies:** only if this phase introduces capped, cold, warm or streamed expert residency.
    - **Requirement:** resident and capped paths give bit-identical routing (IDs and gating scores) and outputs, with complete keyed routing coverage and deterministic ties.
    - **Fallback:** the fully resident path stays as reference and fallback.
    - **Proposed exit addition, pending:** "bit-identical across residency states".
    - It never blocks dense-model work.
- **Out:** an SSD tier, unless measurement shows weights larger than memory. Neither target needs one.
- **Exit gate:**
  - `qualify` records pass for both models;
  - routing and outputs are bit-identical solo and batched;
  - decode within 10% of the pinned llama.cpp on the same files, with the floor fraction over active-parameter bytes published.
- **Risks:**
  - **Launch-bound experts:** Qwen3-30B-A3B's experts are small GEMVs, so the floor fraction may be low.
  - **Imbalance:** expert loads can be uneven within a batch.
- **Size (relative):** L.

### Phase 11: gpt-oss (added 2026-12-11)

- **Goal:** gpt-oss, as part of broad GGUF family support.
- **Depends on:** 10 (it reuses the MoE work: router, grouped expert GEMMs, expert-major layout).
- **In:**
  - alternating banded (sliding-window) and dense attention layers;
  - attention sinks. MLX's steel attention kernel has them; C2.5 compiled them out, so they come back under C2.5's rules;
  - MXFP4 weights, a format from the quant-type coverage track;
  - YaRN RoPE scaling.
- **Exit gate (2026-12-11; Phase 10's shape, updated):**
  - `qualify` records pass;
  - output is bit-identical solo and batched within a configuration (D9);
  - decode is measured as a percentage of our own memory floor, compared with llama.cpp on the same file and with MLX wherever MLX supports the model. This is the parity bar set 2026-12-11.
- **Size (relative):** L.

### Phase 12: Hybrid linear attention, Qwen3.5 and Qwen3-Next (added 2026-12-11)

- **Goal:** the hybrid linear-attention families.
- **Depends on (2026-12-11):** 6 for the dense hybrids such as Qwen3.5-9B, so the phase can start after 6. Its MoE hybrids, such as Qwen3-Next, also wait for 10.
- **In:**
  - Gated DeltaNet kernels;
  - **a new contract item** fixing the order of the chunked state update, so the recurrent state's bits don't depend on how a prompt is chunked or batched;
  - gated attention.
- **Exit gate (2026-12-11):** Phase 11's gate. It first needs this phase's fixed-order rule for the recurrent state update (the contract item above); without it, "bit-identical solo and batched" means nothing for the recurrent state.
- **Size (relative):** L.

### Phase 13: Native compilation and deployment, GraalVM Native Image (added 2026-12-14)

- **Goal:** ExpressoInference as a native executable and a C-compatible shared library, with no separate JVM, built from
  the same source tree as the JVM build.
- **Depends on:** 5 and 5b-1 (13.6 packages Barista's server with the engine), and the feasibility spike 13·S below.
- **Baseline toolchain:** GraalVM Community Edition. Oracle GraalVM's profile-guided optimization (PGO) is evaluated
  separately and is optional.
- **Milestones:**
  - **13.1 Compatibility assessment across all dependencies:** DynamisGPU's FFM bridge, LWJGL/JNI for Vulkan, and the
    Vector API in the CPU paths.
  - **13.2 FFM and native libraries:**
    - downcall and upcall function descriptors registered in build-time reachability metadata;
    - `--enable-native-access`;
    - native library loading.
  - **13.3 AOT compilation** of ExpressoInference.
  - **13.4 A standalone native executable.**
  - **13.5 A C-compatible shared library** (`@CEntryPoint`) and its public ABI.
  - **13.6 A containerized inference service,** with Barista's server. EI supplies engine support. Barista B8 owns the final service distribution and deployment tests. Cupping S7 qualifies a native scanner independently. Include the JVM dependency in any service profile that ships a JVM worker.
  - **13.7 Cross-platform build and distribution.**
    - **Packaging:** a self-contained distribution first.
    - A literal single-file executable remains an objective until the native libraries and shader resources are
      qualified.
  - **13.8 Numerical and performance qualification** (below).
- **Metadata ownership:** each library owns its Native Image metadata, shipped in its jar under
  `META-INF/native-image/...`:
  - Vectrix: the Vector API;
  - DynamisGPU: FFM descriptors, JNI, native resource loading;
  - DynamisMLKernels: shader resources, kernel registration;
  - ExpressoInference: model loading, entry points;
  - NNJavaBridge, where applicable.
- **Qualification (13.8): three arms** — HotSpot 25, HotSpot 25 with the AOT cache, and Native Image. All three use the
  same kernels, shader packaging and weight loading. Measured in each arm:
  - runtime init;
  - Metal init;
  - time to model ready;
  - time to first token;
  - host memory;
  - distribution size;
  - sustained decode and prefill;
  - numerical equivalence.

  It includes a small model and speculative decoding, where host work weighs more.
- **Exit gate:**
  - byte-identical to the JVM reference captures (numerical equivalence is exact);
  - no separate JVM required;
  - sustained decode and prefill ≥ 98% of HotSpot's;
  - a measured reduction in host memory footprint and in cold-start latency;
  - no duplicated algorithms or kernels;
  - JVM and native builds from one source tree.
- **Cold start, measured in parts and optimized:**
  - **Measured:**
    - JVM start;
    - Metal pipeline compilation from MSL source (precompiled shaders are their own, earlier item; see "Precompiled Metal
      shaders" below);
    - weight residency.
  - **Optimization items (2026-12-14), not only measurements:**
    - **Model loading:** memory-mapped weights.
    - **Memory residency:** controlled prefetch and initialization.
- **Early, not in Phase 13 (13·S):**
  - **A feasibility spike after Phase 5** (size S).
  - **A CI smoke job on every change,** keeping the code Native-Image-compatible through Phases 6–12.
  - **The spike and the CI smoke test both build and execute:**
    - load the DynamisGPU bridge;
    - create a Metal device and queue;
    - run a quantized GEMV;
    - run a Vectrix Vector API operation;
    - make an FFM upcall;
    - run an LWJGL Vulkan compute operation;
    - compare the results with HotSpot;
    - run with no JVM installed.
- **Size (relative):** L. Eight milestones, a public C ABI and cross-platform distribution; to be confirmed at Phase 5's
  gate, from the spike.

### Precompiled Metal shaders (added 2026-12-14; independent of GraalVM, earlier than Phase 13)

- **What:** precompiled metallibs (Metal binary archives) for the shipped kernels, in place of compiling MSL at run time.
  Both HotSpot and Native Image builds use them.
- **Why:** Metal pipeline compilation is part of cold start (see Phase 13). The item doesn't wait for GraalVM.
- **Requirement:**
  - results byte-identical between runtime-compiled and precompiled shaders;
  - the offline compile reproduces DynamisGPU's runtime compile options exactly: safe math, fp contract off, precise
    math functions.
- **Gate:** the four frozen captures.
- **Size (relative):** S (proposed).

### Long context: quantized KV cache, opt-in (added 2026-12-11; after Phase 7 unless Phase 5's gate moves it earlier)

- **What:** a quantized KV cache, for example K8/V4, opt-in and off by default.
- **Contract and gates:** its own contract item, and its own accuracy gates and records, separate from FP16 KV.
- **Why:** at 32K context, the floor rises from about 56 to about 77 tok/s on Llama 3.1 8B (the KV read per generated token falls from about 4.3 GB to about 1.6 GB, plus scales).
- **Supersedes** the deferred INT8 KV item (one scale per token and KV head, stored quantized and dequantized to FP16 on read on M4). That design is the starting point.
  - **Now KVC's format G (2026-12-23):** KVC owns the 8-bit formats G and H and their adoption decision. This track keeps the formats with fewer than 8 bits on either side (K8/V4, SealKV's K4V4), its dependency on Phase 7 and the timing decision at Phase 5's gate. KVC's results are an input to that decision where they exist, never a condition of it.
- **Finer groups (2026-12-11):** the accuracy gates also compare scales per group of 32 dimensions, which Magnitude uses and which 4-bit values may need.
- **Timing (an open decision for Phase 5's gate, 2026-12-13):** after Phase 7 as planned, or ahead of Phases 6 and 7 if long context is a priority. Inputs: the 32K %-of-floor after Phase 3, and SealKV's Apple measurements (encode cost, in-loop reconstruction cost).
- **Leading reference (2026-12-13): SealKV** (see Sources), alongside the simpler K8/V4 plan. Its K4V4 stores 4.41 bits per value, which would cut the 32K KV read from about 4.3 GB to about 1.2 GB per token: the 32K floor would rise from about 56 to about 85 tok/s.
  - **Measured on Apple before choosing,** against a plain K8/V4 or INT4 baseline:
    - the encode cost per sealed 16-token block;
    - the reconstruction cost inside C2.4's inner loop (on H100, their table lookup is a named bottleneck).
  - **Contract terms if adopted:**
    - an opt-in mode with its own captures and KL gate;
    - a fixed rotation seed;
    - deterministic encoding;
    - sealing a function of position only, so prefill and decode reach the same state.
- **Size (relative):** M.

### KV compression and retrieval

The independent KVC design covers INT8 prompt and generation caches. Its adoption decision remains open for each format. KVR proposes sparse attention with periodic refresh on Metal. LC retains the Phase 7 timing decision and the sub-8-bit formats. [KVC design and milestones](research/kv-compression.md) · [KVR design and milestones](research/kv-retrieval.md)

### Track: quant-type coverage (cross-cutting; added 2026-12-11)

- **Formats:** Q5_K, Q8_0, IQ4_XS, MXFP4 and others, ordered by how common they are on Hugging Face.
- **Each format needs:**
  - kernels;
  - a CPU twin;
  - conformance tests;
  - an accuracy gate.
- **Scheduling:** each phase decides which formats it must support (see "Rules for every phase"). MXFP4 is due with Phase 11.

### Deferred: MLA and dynamic sparse attention (2026-12-11)

- **MLA (DeepSeek):** the models that use it are mostly too large for 128 GB.
- **Dynamic sparse attention:** model-specific, or it changes outputs relative to dense attention. That includes the Quest-style page selection recorded earlier as a later opt-in study.
- **Constraints, if either returns:** neither may change the default mode's bits.

### Deferred: CUDA / DGX Spark (prerequisites only)

Prerequisites, all useful on Apple too:
- keep kernels in Slang, with fixed-order semantics stated independently of the backend;
- a DynamisGPU CUDA provider interface;
- fingerprint-keyed device profiles (exist);
- cross-backend conformance through CPU references (exists);
- a direct backend-to-backend identity test (thin today).

Nothing else until there is access to the hardware.

## Ideas (unscheduled; added 2026-12-13)

Ideas with a trigger, not yet in a phase. Each names what would make it worth scheduling and what must be proved first.

| Idea | Trigger | Prerequisite | Determinism | References |
|---|---|---|---|---|
| **Persistent decode megakernel:** one long-running kernel executes the decode step's instructions in place of one launch per operation (Hazy Research's "No Bubbles" reaches ~78% of H100 bandwidth on Llama-3.2-1B). Not Phase 3. | A host or launch gap left after Phase 3's pipelining and fusions; or small models in Phase 6, where per-launch overhead dominates. | Prove a forward-progress guarantee for spinning threadgroups on Metal and Vulkan (cross-threadgroup counters with ordered visibility) before any kernel work. | Counters gate only when an instruction starts; each instruction's reduction order stays fixed by the contract. | "No Bubbles" (Hazy Research, 2025-05-27); HazyResearch/Megakernels (Sources). |
| **SealKV for the quantized KV cache:** K4V4 at 4.41 bits per value; the 32K floor would rise from about 56 to about 85 tok/s. The lead reference for the long-context track (after Phase 7), alongside the simpler K8/V4 plan. | The long-context track opens (after Phase 7, or earlier if Phase 5's gate moves it). | Measure on Apple, against plain K8/V4 or INT4: the encode cost per sealed 16-token block, and the reconstruction cost inside C2.4's inner loop. | If adopted: an opt-in mode with its own captures and KL gate, a fixed rotation seed, deterministic encoding, sealing by position only. | SealKV (Sources); details under "Long context: quantized KV cache". |

### Dynamic tokenization (optional model capability)

NNJava coordinates the proposal in `ljramones/NNJava`, `docs/roadmap.md`, under **Dynamic tokenization**.
The existing streaming, chat, speculation and prefix-cache milestones proceed independently. Phase 5b-1
still requires Phase 4 and qualified 5x. EI owns chat rendering in 5b-2.

- **DT0–DT6, design review.** EI can review embedding inputs, numerical rules, rotary position support
  and the export contract while NNJava evaluates the training hypothesis. NNJava owns the DT6 model,
  composer, manifest and reference cases. EI can load them independently of the trainer. A packaging
  bridge is optional.
- **DT7, first required EI execution.** Validate the DT6 bundle and invoke a pinned, compatible BurrToken
  runtime planner on the prompt. Run the exported composer, keep dense KV slots separate from rotary
  positions and generate ordinary token IDs. Check plans, positions, vectors and logits against NNJava’s
  references. Verify request isolation and replay. Record the model, composer, tokenizer, plan, budget,
  position convention, numerical mode, backend and sampler settings in the receipt.
  Preserve all four frozen captures (4K and 32K, default and fast exact). Compare the embedding-input
  path at K = 0 with ordinary lookup on the same checkpoint. Qualify nonzero budgets and each numerical
  mode separately with their own captures.
- **DT8, system value and adoption.** After DT7, EI leads matched end-to-end evaluation with both partners.
  Compare K = 0 and enabled on the same checkpoint, then compare the candidate and the ordinary model at
  matched quality. Measure time to first token, total latency and memory, including planning and composition.
  Projected speedups do not count toward acceptance. Decide adoption separately for each supported
  configuration and retain a tested ordinary model and runtime for rollback. Reject an incompatible bundle.
  Ordinary fallback requires a valid manifest declaring that mode and the caller’s permission.
  For supported distribution, BurrToken publishes and verifies the planner, both consumers pin it,
  NNJava rechecks its export and EI qualifies the exact distribution candidate. Make the qualified
  runtime available before advertising model support.
- **DT9, optional growing sessions.** After DT8 technical evidence, BurrToken T6 identifies stable
  boundaries. EI Phase 7 can reuse KV only after checking the model, policy, vectors, positions and
  segment history. Qualify append, edits, rollback and isolation separately. NNJava owns any retraining.

## Sources (design references; added 2026-12-13)

External work the roadmap draws on. Design references only, unless marked otherwise: no code is taken without a provenance entry.

| Source | License | Use | Read for |
|---|---|---|---|
| HazyResearch/Megakernels | MIT (its ThunderKittens submodule's license is checked separately) | Design reference only: CUDA on H100/B200, no Metal-portable code. Linked to the persistent decode megakernel idea. | The ahead-of-time instruction scheduler; per-chunk completion counters; shared-memory paging. |
| SealKV (Dao-AILab; arXiv 2612.02036) | Apache-2.0 | Leading reference for the quantized KV cache (after Phase 7). | K4V4 at 4.41 bits per value; its sealed 16-token blocks and rotation; the costs to measure on Apple (encode per block, reconstruction in attention's inner loop). |
| Basalt (jesdga95/basalt) | MIT | Reference only, not a kernel source: CUDA on NVIDIA Blackwell (sm_120/121), nothing runs on Apple. For Phase 5b's API surface and Phase 10's weight quantization. | Its server's OpenAI- and Anthropic-compatible APIs (the endpoints and streaming Barista's server mirrors; Phase 5b-1's engine API serves them); STQ-Trellis packs: mixed-bitrate trellis weight quantization per expert, 1.5–4 bpw, for MoE models (Phase 10). |
