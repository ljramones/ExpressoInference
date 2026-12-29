# ExpressoInference research log

## Research index · 29 December 2026

| Question | Evidence and decision |
|---|---|
| Which engine, workload and timing boundary qualified? | [Release comparisons, startup, MoE and heterogeneous execution](research/engine-evidence.md) |
| Can five-row verification or shared-prefix serving reduce time? | [SPA and speculative alternatives](research/shared-reads.md) |
| Which exactness hazards gate speculative verification, cross-request sharing and MoE residency? | [EI-IRX investigations, the exactness reference, outcomes and the Phase 4 gate decisions](research/ei-irx.md) |
| How much whole-context KV fits at each precision? | [KVC formats, arithmetic, gates and lifecycle](research/kv-compression.md) |
| Which history must be read, recomputed or retained? | [KVR, external memory and bounded state](research/kv-retrieval.md) |
| When can a tokenizer or model change enter the engine? | [5x qualification](roadmap.md#phase-5x-shared-tokenizer) · [Dynamic tokenization](roadmap.md#dynamic-tokenization-optional-model-capability) · [NNJava research](https://github.com/ljramones/NNJava/blob/main/docs/roadmap.md) |


What the measurements found, newest first, with the key numbers, what each finding changed and where its data lives; the phase reports hold the detail. Add an entry whenever a finding changes a decision or disproves an assumption, negative results included, and review the log at each phase gate. Unless an entry says otherwise, figures come from the 40-core Apple M4 Max running Llama 3.1 8B Instruct Q4_K_M, and decision ids (D1–D9) and contract items (C2.1–C2.8) are those of the Phase 2a design (contract v2).

### 2026-12-28: Inferrax's verifier never matched single-token decode; no additional rollback damage was observed at the tested boundaries (an external system; not EI)
- Evidence: Inferrax `122c14f`, a Qwen4-35B-A3B 4-bit MoE on the M4 Max, as corrected in the IRX-1R-A1 package.
  - **Verification:** forced rejection with repair equalled unrejected verification at 89/89 post-window observations. Unrejected verification equalled ordinary single-token decode at 0/89, and winners changed at 4 of 37 unique prompt positions. No additional rollback damage was observed at the tested boundaries. The span-matched rule was inconclusive, and there are no direct hidden-state digests.
  - **Residency:** under a 6 GiB expert cap, logits differed from prompt position 0. The mechanism is unresolved.
- Consequence:
  - Ordinary deterministic single-token execution with speculation off is EI's exactness reference for every new path, and a verifier compared with itself does not qualify it.
  - EI-IRX-3 (Phase 4) and EI-IRX-4 (Phase 10, conditional) are proposed.
  - 2026-12-29: after independent review, the maintainer adopted the Phase 4 gate decisions (A5 and A6 restored, the Bits gate strengthened, EI-IRX-3 planned first). Nothing has run.
  - No EI throughput is inferred.
- Record: [EI-IRX](research/ei-irx.md); IRX-1R-A1 package SHA-256 `c004041969d50f010ec292d31d6e178a9181dd0361f4e53d1439d1f8f3f03e5b`.

### 2026-12-26: Five-row SKINNY (R5) and R8 keep every bit at 4K and 32K in both modes; explicit R1 leaves a row unwritten; no qualified timing (SPA-1)
- Evidence: SPA-1 on the Phase 4 groundwork port.
  - **Bits:** R5 and R8 kept projection bits at every useful width 1–16, plus integrated parity (full logits, draws, committed KV) at 4K and 32K in DEFAULT and FAST_EXACT. 28/28 frozen logit vectors matched. No speed claim follows.
  - **R1:** row 1 kept its sentinel `0xa5a5` because R = 1 sets rowBase to zero while the host submits two y-groups.
  - **Timing:** no qualified timing observation; the only R4-A trace ran with the display on.
- Consequence:
  - R1 is rejected for multi-row use and kept as a negative control.
  - R5's speed is undecided, and a matched R4/R5 comparison with attention fixed is proposed.
  - SPA-1 changed no Phase 4 gate.
- Record: [SPA-1](research/shared-reads.md#spa-1-five-row-skinny); review archive SHA-256 `def96fdb1988d6944075ca4e2dbea0a628b1d7af8b7fe74caaed3f3f27011653`.

### 2026-12-14: A hardware exp2 would break C2.4's cross-backend bits, and C2.4's software exp costs under 0.05 ms per token today (design rationale, with a caveat for the shared KV read)
- Evidence: every FP32 input in [−70, 0], the whole range C2.4's exp sees (1,116,471,298 values), on the M4 Max.
  - **Hardware exp2 against the contract:** `exp2(x·log2e)` differs from the contract's software exp on 12.05% of
    inputs, by up to 60 ulp. Most of that comes from rounding x·log2e to FP32 before the exp2; against a correctly
    rounded exp2 of the same argument it differs on 9.79%, by up to 2 ulp.
  - **Same GPU, different compile mode:** Metal and MoltenVK share the exp2 instruction, so their exp2 bits agree. But
    `exp` itself varies with the compile mode on the same GPU: Metal's fast-math `exp` and MoltenVK's `exp` (compiled
    precise) disagree on 3.66% of inputs, by up to 60 ulp.
  - **The contract's software exp** gives identical bits on Metal (hand MSL and Slang) and MoltenVK, within 1 ulp of the
    correctly rounded exp.
  - **Cost** (unprofiled, KV cold, arms interleaved, ×32 layers): switching to the hardware exp2 would save 0.017 ms per
    token at 4K and 0.039–0.052 ms at 32K. Removing the exp entirely would save 0.019 and 0.023–0.046 ms. Today's C2.4
    is memory-bound, so the exp barely shows.
- Consequence:
  - The contract keeps the software exp, and the bit-identical faster exp wasn't built: its bound is under the
    maintainer's 0.10 ms threshold.
  - **Caveat:** once a threadgroup serves several query rows from each K/V load, the kernel stops being memory-bound and
    the exp shows. On the shipped two-row kernel its cost is 8–9× the one-row figure (+4.2 µs per pass at 4K, +13.9 at
    32K). Indicatively that is ~0.07 and ~0.22 ms per token at four rows. The shared KV read is therefore reported net
    of the exp cost, and the faster exp is built if that cost crosses 0.10 ms at either depth (the maintainer,
    2026-12-14).
- Record: `phase3/c24-exp-2026-12-14/report.md`; DMK `b80ee8e` (`C24ExpProbe`, test-only).

### 2026-12-14: GEMV savings transfer to the engine at ~0.85, not 0.6 (assumption disproved)
- Evidence: Phase 3 ladder S1, the one-row SKINNY entry against the generic SKINNY in one jar (bit-identical, 5
  interleaved rounds per depth).
  - **Engine speed:** 4K went from 75.29 to 77.62 tok/s (0.41 ms saved); 32K from 45.37 to 46.42 (0.40 ms).
  - **Kernel time:** profiled, the SKINNY family (q, the stacked q|k|v, o and the head) fell by 471 µs per token at 4K
    and 473 at 32K. The unprofiled saving was 0.86× and 0.85× of that.
- Consequence: Phase 3 projects the remaining GEMV items at 0.85 of their profiled or standalone savings (the
  maintainer, 2026-12-14). Latency-bound kernels on the critical path keep 1.0 (the norm transferred fully).
- Record: `phase3/ladder-s1-2026-12-14/`; Phase 3 design note section 15.

### 2026-12-14: Our small decode kernels run at llama.cpp's per-call speed; the RMS norm was the only outlier (negative result)
- Evidence: shader-timeline traces at 4K and 32K for ours, llama.cpp b12977 and MLX, decode rows only, recorded
  durations cross-checked start to dependent start.
  - **Per call:** the attention combine, RoPE and the KV write run at 1.0–1.2× llama.cpp's per-call time. The combine is
    about 10 µs per token behind, RoPE 11–13 µs at 4K and level at 32K, the embedding 2–4 µs.
  - **Where we spend less:** one KV-write dispatch where llama.cpp uses two; SwiGLU and the residual adds folded into
    our GEMV epilogues, where llama.cpp spends 0.04–0.2 ms per token on separate kernels.
  - **The sampler** (~19–24 µs per token) has no llama-bench counterpart, since llama-bench doesn't sample.
- Consequence:
  - Nothing was rewritten.
  - The small kernels' remaining cost is their 96 dispatch transitions, which the RoPE + KV-write fold removes.
  - The qualification reports sampling separately.
  - A bit-identical sampler rewrite becomes the first follow-up if the final qualification lands within ~20 µs per
    token of a tier boundary (the maintainer, 2026-12-14).
- Record: `phase3/small-kernel-sweep-2026-12-14/ranking.md`.

### 2026-12-14: The fast RMS norm saves 0.77 ms per token at 4K and 0.71 at 32K in the engine, above its 0.31–0.54 ms projection (assumption disproved)
- Evidence: Phase 3 ladder N, one jar with the shipped and fast norm selected by a switch, 5 interleaved rounds per depth, display off on all 20 runs.
  - The fast norm keeps each thread's values in registers, issues its loads up front and keeps the reduction tree, so its output is bit-identical. It passed the bits gate.
  - At 4K, generate() went from 71.17 to 75.38 tok/s: ×1.058 paired (range 1.054–1.066), 0.77 ms saved.
  - At 32K, it went from 43.87 to 45.39 tok/s: ×1.032 paired (range 1.031–1.105), 0.71 ms saved.
  - Profiled, the 65 norms per token went from 1,008 to 399 µs at 4K, a 0.61 ms change. The unprofiled saving is larger than that, 1.27× at 4K and 1.05× at 32K, so no discount applied in the engine.
  - The 4K long-prompt request (128 tokens after prefill) ran in two clock states per run, ~13.5–14.2 ms and ~15.3–16.3 ms, in both arms. Within each state the fast norm saves 0.7–0.8 ms. The request medians in the summary mix the two states.
- Consequence:
  - Measured, the norm replaces the projection's 0.6 discount; the other Phase 3 items' projections stay as estimates until measured.
  - On ladder N, without the matched qualification, 4K reaches the third tier (75) and 32K the second (45.3). The first tiers are 1.07 ms away at 4K and 0.98 ms at 32K. The remaining items are projected at 0.73–1.32 ms at 4K and 0.50–1.05 at 32K.
- Record: `phase3/ladder-n-2026-12-14/` (campaign/summary.md, display-check.md); the kernel's equality evidence in `phase3/norm-fast-2026-12-14/`.

### 2026-12-14: Concurrent encoding with barriers is slower than serial encoding for single-token decode (negative result; Phase 3 drops it)
- Evidence: a synthetic decode step, unprofiled: 389 dispatches with the 8B step's per-kernel bytes and threadgroup counts, cold, one command buffer per step, 3 × 100 interleaved rounds, display off.
  - A dependent transition in a serial encoder costs ~2.1 µs at 4K and ~1.1 µs at 32K. That is the same depth dependence as the engine's own price per removed dispatch (4 µs and 1.6 µs, Phase 3 ladder A).
  - A concurrent encoder with a buffer barrier before every dispatch: +0.28 ms per step at 4K, +0.30 at 32K, against serial.
  - Barriers only on the decode chain's true dependencies (10 per layer): +0.15 ms per step at both depths.
  - A barrier costs more than the serial encoder's own drain: 2.67 against 2.16 µs, measured on one-threadgroup dispatches.
  - Decode's only independent work (k and v beside q, RoPE k beside RoPE q) doesn't make up the difference. Switching pipelines on every dispatch costs nothing measurable.
- Consequence:
  - The DynamisGPU concurrent-encoding prototype is dropped for Phase 3, with no ABI change (the maintainer, 2026-12-14). Revisit in Phase 7, where batching creates independent work.
  - The dispatch lever is removal by fusion only, starting with RoPE and the KV write folded into the q|k|v epilogue, bit-identical.
- Record: `phase3/morning-2026-12-14.md` (section 3), `phase3/item1-window-2026-12-14/`, the harness `phase3/dispatch-bw/`.

### 2026-12-14: A trace's recorded kernel durations miss part of each kernel; MLX's 32K attention is level with ours, not faster (assumption disproved)
- Evidence:
  - In Metal System Trace's shader timeline, MLX's first attention pass has a recorded duration of 259.6 µs (median, 32K). Its dependent second pass starts 301.5 µs after the first pass starts. Ten percent of the recorded durations would imply 592 GB/s, above the M4 Max's 546 GB/s theoretical peak.
  - Measured from a kernel's start to its dependent successor's start: ours 296.8 µs, llama.cpp 286.0, MLX 301.5.
  - MLX reads the same KV bytes: FP16, 8 KV heads × 128, every key, no window, mask or quantized cache.
  - The recorded durations also come in 1.29 µs steps.
- Consequence:
  - Kernel-time comparisons between engines from traces use the start-to-dependent-start basis, or standalone unprofiled timings on one basis.
  - Phase 3's "time outside kernels" figures (ours 1.2–1.5 ms, llama.cpp ~0.3, MLX ~0.05) were on mixed bases and are superseded by the entry above.
- Record: `phase3/morning-2026-12-14.md` (section 2), `phase3/trace-32k-2026-12-13/`.

### 2026-12-14: The GPU's peak read bandwidth is ~526 GB/s; the 498.7 GB/s floor (MLX's 4 GiB sum) understates it by ~5% (gate unchanged)
- Evidence: read kernels timed by command-buffer timestamps, display off, 3 rounds.
  - The fastest pattern reached 525.7 GB/s median (max 526.9): four 16-byte loads in flight per thread, a small contiguous block per threadgroup (20,480 groups × 256 threads), over 128 MiB cold buffers. That is 96% of the 546 GB/s theoretical peak.
  - MLX's 4 GiB sum measured 502–505 GB/s the same morning (Phase 1: 498.7).
  - Wider loads, more loads in flight and two buffers all stayed at 493–512. Address locality decides it: the same kernel over 4 GiB, with 210 KB per group, gave 500.
- Consequence:
  - Recorded only; the floor and gate stay at 498.7 (the maintainer, 2026-12-14).
  - Percent-of-floor figures overstate efficiency by ~5% against the measured peak. At 526: the fused up+gate GEMV runs at 92%, the head at 84%.
- Record: `phase3/morning-2026-12-14.md` (section 4), `phase3/item1-window-2026-12-14/`.

### 2026-12-13: Split-K attention loses bit reproducibility when the split count follows load; C2.4's plan depends on the key count only (design rationale)
- Evidence:
  - Flash-decoding splits a query's keys into chunks, attends to each in parallel and then combines the partial results. The combine is a floating-point reduction, so its result depends on the split count.
  - Engines that choose the split count from load or batch size give a request different bits depending on what else runs.
  - C2.4 fixes its partition plan as a function of the key count only (32·NSG streams), so a key count always gives the same splits and the same combine order.
  - Prompted by an external FP32 decode-attention baseline on an RTX 4060 (one block per head, 32 heads, ~33 GB/s of 272; the maintainer, 2026-12-12).
- Consequence:
  - It is the concrete example of what deterministic means for an engine in `docs/why-expresso.md`, section 5.
  - It is why the short-context C2.4 candidate (more splits at 2K–4K, entry below) is a versioned plan change under Rule A, not a tuning knob.
- Record: contract v2, C2.4; Phase 3 design note, sections 8a and 9.

### 2026-12-13: The 16K slow-step bursts are a GPU clock transient, not a C2.4 boundary (hypothesis disproved)
- Evidence:
  - The 2b depth sweep missed its straight-line fit at 16K (+2.60%) on bursts of slow steps: 23–32 of 512 per 16K run, about 29 ms instead of 18.
  - The 16K probe (7 runs at 12K, 16K and 20K) found bursts starting at different key counts in every run and cycle. A key count slow in one cycle ran fast in another, and 2 runs had no bursts. 12K had more bursts than 16K.
  - During bursts every kernel slowed by 1.2–1.8×, the canary by 1.63× (2 profiled steps; every unprofiled burst step was ~1.6× slow).
  - Most bursts start in the first ~10 s of decode after a long prefill.
- Consequence:
  - 2b's smooth-fit row closed as "not met as specified; explained by a GPU clock state" (the maintainer, 2026-12-13).
  - Phase 3 measures the transient after pipelining, which changes the GPU's idle pattern, including its effect on a reply's first tokens after a long prompt.
  - Depth-curve gates judge per-step medians and report bursts separately.
- Record: `phase2b/probe-16k-2026-12-13/` (report.md, summary.md).

### 2026-12-13: The 32K flip is a GPU clock state, moved by the display and by background load (resolves the open 2026-12-12 entry)
- Evidence, from an overnight run: 138 runs of 0.2.0 at 32K in alternating display-on/off blocks, background load sampled every 20 s.
  - **On the GPU, not the host:** the host gap stayed at 1.11–1.18 ms in every state, while GPU time and the canary moved. Slow runs: GPU 24.24 ms vs 23.26, canary +10%. Fast runs: 22.32 vs 22.75.
  - **Display:** on cost 2.3% (generate() 40.66 vs 41.61 tok/s). Display-on runs without the Aerial wallpaper animating were 0.9% faster.
  - **Background load:** it made display-off runs faster (mediaanalysisd blocks +0.7%; an App Store update window pushed them to the fast state) and display-on runs slower (the slow state).
  - **Power and thermal are excluded:** AC and High Power mode all night, no thermal warning, no sleep, no memory pressure.
- Consequence:
  - Every timing gate, MLX included, runs with the display off and A/B arms interleaved (README, Measurement conditions).
  - The bench environment changed (the maintainer, 2026-12-13 10:18): automatic App Store updates are off, and the lock screen and wallpaper are a still image, with no Aerial and no screen saver. Those were the two background loads behind the overnight states. The 16K probe (10:20–10:41) ran with these settings.
  - Long-context stability is judged within one display state; it reproduced in both (0.47% and 0.60% across sets).
  - Phase 3's 32K baseline is the 2b head's.
  - The mechanism, a shared performance state set by total load, is a hypothesis.
- Record: `phase2b/overnight-2026-12-12/` (summary.md); `phase2b/gate-evidence-2b-2026-12-12.md`.

### 2026-12-13: C2.4's KV read rate rises with depth, from 203 to 435 GB/s, so decode time isn't linear in depth
- Evidence: in the 2b depth sweep, profiled attention.decode read 203, 281, 313, 370, 405 and 435 GB/s at 1K, 2K, 4K, 8K, 16K and 32K; the marginal rate is ~452 GB/s. A straight line through GPU ms per token misses by up to 2.2% even on per-step medians.
- Consequence:
  - From Phase 3 on, the depth criterion is each depth within 2% of a fixed non-attention cost plus attention's measured time. It was changed post hoc, and 2b's row stays "not met as specified".
  - A Phase 3 candidate, after pipelining and the fusions: more C2.4 splits at short contexts, worth about 0.5 ms per token at 4K if 2K–4K reach ~440 GB/s. More splits change the combine order, so it's a versioned C2.4 plan change under Rule A.
- Record: `phase2b/overnight-2026-12-12/summary.md` (depth sweep); Phase 3 design note section 8.

### 2026-12-13: The per-dispatch profile misstates small kernels; fusions are ranked by unprofiled A/B (method lesson)
- Evidence:
  - The K/V projection GEMV profiles at ~1,000 µs per step at 4K and 32K but ~680 at 1K, 2K, 8K and 16K on the 2b head, and at 1,379 at 32K on 0.2.0.
  - 0.2.0's and 2b's unprofiled GPU time at 32K are equal (22.75 vs 22.74 ms).
  - Summed dispatch times exceed the unprofiled step by up to 0.58 ms.
- Consequence: the profile finds candidates; unprofiled A/B runs, interleaved and display off, rank and accept them.
- Record: Phase 3 design note section 8b.

### 2026-12-13: Cached sampler scratch tightened generate()'s 32K reload spread to 0.24%
- Evidence: over 5 consecutive 32K reloads with the display off, the 2b head's generate() spread was 0.24%. 0.2.0's 5-run windows had a median of 0.73% (21 windows, 0.14–6.29%). decode(), which never used the sampler, was unchanged (0.74% vs 0.80%).
- Consequence: per-encode allocation added reload-to-reload variation in generate(); the clock states (entry above) are a separate, larger effect. Only 5 runs: an indication, not a proof.
- Record: `phase2b/gate-evidence-2b-2026-12-12.md` (reload spread row).

### 2026-12-12: The 32K two-state flip did not appear in the 2a gate campaign
- Evidence: W7-3 (published 0.2.0 against PR #5, 5 ABBA pairs per depth): all 16 runs at 32K, warm-ups included, stayed in one state, with decode at 41.1–41.95 tok/s. Every run held a wake assertion on AC in High Power mode, with no thermal limits; the display was off for every 32K run but the first. At 4K, mixed runs (one cycle below 97% of the arm's best) clustered while the display was on and the maintainer was at the machine, but the four warm-ups with the display on were all in the fast state.
- Consequence: one campaign without the flip neither confirms nor rules out a power-state cause. The 2a gate was judged on per-pair ratios, which don't depend on the flip. Phase 3's 32K baseline still waits for the cause; 2b's diagnostics look for it (proposed: alternate display-on and display-off blocks overnight).
- Record: `phase2a/w7-3-2026-12-12/` (summary.md, power-join.md).

### 2026-12-12: Idle sleep disconnected a CI runner mid-job (method lesson)
- Evidence: the benchmark Mac idles to sleep after 1 minute on AC (`pmset sleep 1`). It slept at 13:55 during a DynamisMLKernels CI run, and the Apple validation job lost its runner. That was first misread as CPU starvation.
- Consequence: every unattended run, including CI waits and overnight campaigns, holds a wake assertion (`caffeinate -i -s`); campaign drivers refuse to start without one (`require_wake_assertion.sh`); the release checklist says so.
- Record: release checklist ("Unattended runs hold a wake assertion").

### 2026-12-12: CI's Apple validation jobs failed on Metal compiler-service crashes, not on the code (method lesson)
- Evidence: at 17:15 and 17:17, MTLCompilerService crashed 33 times (SIGSEGV in `MTLCompilerObject::patchReflection`, under `MTL_SHADER_VALIDATION=1`, macOS 26A434). Two jobs in different repos failed with "dg_pipeline_create_specialized: Unknown Metal failure". The same suite under the same settings passed locally, 2,525 of 2,525, and both jobs passed on rerun. The jobs held the GPU lock throughout and overlapped no other GPU work.
- Consequence: when a validation job fails with "Unknown Metal failure" at pipeline creation, check `~/Library/Logs/DiagnosticReports` for MTLCompilerService crashes in the job's window before debugging the code. One rerun is allowed, and only when the suite passes locally under CI's settings; if it recurs on the rerun, stop and triage (the maintainer).
- Record: `phase2a/mtlcompiler-crash-2026-12-12/`; DynamisMLKernels #17 and NNJava #24 reruns.

### 2026-12-12: C2.4 and C2.5 read a flat page table, not a segment table (assumption disproved)
- Evidence: 2a's plan had attention address pages through a page → (segment, page) table, so that 2b's KV segments wouldn't edit the kernels. Both kernels read `(table[j / pageSize] · kvHeads + kvHead) · pageSize + j % pageSize` from one KV buffer per layer, with no segment field. `PagedKvCache` fixes its page count when it is created.
- Consequence: amendment C was restated. 2b grows each layer's pool by reallocating and copying, geometrically and one layer at a time, and reserves up front when a request's maximum length is known. There are no segments and no kernel change. Growth invalidates recorded steps that bind the old pools, and the gate covers bits and replay across a growth, the pause, and forks. 2a's "pages are reached through the segment table" item is superseded.
- Record: Phase 2b in the roadmap (amendment C, restated 2026-12-12).

### 2026-12-12: The portable parameter block is 128 bytes, too small for per-row sampler settings
- Evidence: DynamisGPU reports `maxParameterBytes` 128 on native Metal and 4,096 on MoltenVK, and Vulkan guarantees only 128 bytes of push constants. The sampler's per-row settings take 32 bytes a row, 512 bytes for 16 rows.
- Consequence: rows that share settings put them, with each row's position, in a 124-byte block, asserted at 16 rows or fewer per dispatch. Rows with different settings use a ring of buffers, one per encode in flight. Phase 7's batching makes that the main path, so both paths are built and gated separately.
- Record: Phase 2b in the roadmap (no scratch allocation, sampler settings).

### 2026-12-12: NNJava's exact tier is bit-identical to a CPU twin built from DynamisMLKernels' twins
- Evidence: a Java twin of the Q4-FP16-LONG exact tier matches the GPU (Metal, reproducible mode) byte for byte on all 41 rows of a 512-token prompt and 40 decode steps. It composes `QuantizedGemm.reference`'s order, `AttentionF16.reproducibleReference`, `DecodeAttention.reference`, `Norms.fixedRsqrt` with the fixed RMS order, and `ReproducibleMath.sigmoid`. Breaking one piece (TILED decode, a double-precision rsqrt, fma in the norm's sum, unrounded projection inputs, `Math.exp` in SiLU, interleaved RoPE) leaves 0 or 1 of 40 rows identical. No SiLU input reached the subnormal band (lowest −25.9). The CPU twin runs the trajectory in about 3 s.
- Consequence: option (c) holds. The exact tier's gate is byte equality with the twin, and torch becomes a tolerance check (top-1 and KL). Coverage is being extended across the C2.2 prompt boundaries and a C2.4 partition change, and to MoltenVK and lavapipe, before the gate is wired in.
- Record: NNJava exact-tier twin (2026-12-12).

### 2026-12-12: Validation-interaction failures only show up in a validation-mode run (method lesson)
- Evidence: DynamisMLKernels 0.2.0's candidate passed every local fidelity run, then failed CI's Apple validation job. DynamisGPU 2.1.0 refuses over-budget pipelines at creation, and Metal shader validation about doubles a kernel's group-shared memory, so a threadgroup-memory test errored only there. A full local validation run with CI's environment reproduced it exactly; a single-test run did not. Metal validation needs `MTL_SHADER_VALIDATION=1` and `MTL_DEBUG_LAYER=1`. MoltenVK validation uses the Vulkan SDK's validation layer with Metal validation off, as CI runs it.
- Consequence: the release checklist runs the full conformance script locally in validation mode, on Metal and MoltenVK with CI's settings, before a release PR. The test was fixed, and 0.2.0 shipped with the same bundle bytes.
- Record: DynamisMLKernels 0.2.0 release (PR #16); release checklist.

### 2026-12-12: A `$(date)` in a driver's status line reset `$?` to 0 (method lesson)
- Evidence: `cmd; echo "$(date) exit $?"` logs the substitution's status, not `cmd`'s, in bash, zsh and sh alike. An audit found the pattern on 15 lines in 14 queue drivers and evidence scripts, and rechecked each logged result against its own test output. All held except one: on 2026-12-11, three runs of a DynamisGPU queue-counter test were logged "exit 0" though each had failed. The failure was briefly read as a flaky test, then traced to the branch under test, fixed, and rerun 3/3.
- Consequence: drivers capture the status first (`rc=$?`), a checker flags the pattern, and results are judged from test output (test counts, completion markers), never from a driver's exit line.
- Record: exit-status audit (2026-12-12).

### 2026-12-12: C2.8's fast exact arithmetic carries NNJava's exact-tier violations (hypothesis disproved)
- Evidence: against the v2 precision-matched reference, NNJava's exact tier has 153 violations of 0.03 + 0.003·|ref| (max 0.0444) with C2.8 on. Reverting one piece at a time raises the count: the fixed norms 11,465, attention's acc·fl(1/l) 620, SKINNY routing 13,883, all four together 3,775. The exp floor never triggers.
- Consequence: each C2.8 piece moves the kernel toward the reference, so modelling C2.8 in the reference won't clear the 153; they come from arithmetic the reference doesn't reproduce. The options went back to the maintainer.
- Record: NNJava exact-tier ablation (2026-12-12).

### 2026-12-12: Open: 32K generation flips between two states, about 40 and 42.4 tok/s, cause unknown (resolved 2026-12-13: a GPU clock state, see above)
- Evidence: in both arms of the 32K port checks, generation alternated run to run between about 40 and 42.4 tok/s, machine-wide. The canary didn't track it: 24 runs were rejected, and runs at both speeds had `ffn_down` canaries near 2,900 µs. Pairs where both arms ran at the same speed gave 0.996–1.002 (6 pairs).
- Consequence: assigned to Phase 2b's diagnostics (32K reload spread, the 4K→32K transition). Phase 3's 32K baseline waits for its cause (the maintainer, 2026-12-12).
- Record: W5 report (Speed, Decode baseline for Phase 3); port checks with the fix, 4K and 32K; overnight record 2026-12-12.

### 2026-12-12: The SKINNY row-group port slowed one-row decode with a runtime offset in every activation address
- Evidence: paired port against no port, 3 rounds: generate() 0.965× at 4K and 0.982× at 32K; the Slang SKINNY kernel took 17% more per step. `rowBase = group.y * QROWS` put a runtime `rowBase * lda` into every activation address, one-row pipelines included. Found by the paired port/no-port check; the campaign against pre-W5 couldn't isolate it.
- Consequence: fixed with `rowBase = QROWS > 1 ? group.y * QROWS : 0` (`aa66d0d`, DynamisMLKernels #15), so one-row pipelines compile as before: 0.998× at 4K over 3 rounds, 0.994× and 0.995× at 32K.
- Record: W5 report (Speed 3–4); port check and port checks with the fix (2026-12-12); DynamisMLKernels #15.

### 2026-12-12: Returning the full logits row costs under 1% of decode
- Evidence: on W5 with the fixed port, generate() (reads back only the token) and decode() (reads back 128,256 logits) differ by under 1%: 66.9 against 67.1 tok/s at 4K, 42.4 against 42.6 at 32K (fast state).
- Consequence: the caveat that our decode figures carry a logits download no longer matters; the explainer's generation note says readback costs under 1% (ExpressoInference #20).
- Record: W5 report (Decode baseline for Phase 3).

### 2026-12-11: Pinned reference environments under `/tmp` get lost
- Evidence: NNJava's Torch reference environment and the SmolLM2 weights lived under `/tmp` and were gone when W6 needed them; system Python has no Torch.
- Consequence: NNJava's contract-v2 fixture regeneration and tier gates were blocked. The maintainer's rule: pinned environments live in a durable cache, with a committed lockfile and setup script, and weights recorded by hash and source revision.
- Record: overnight record 2026-12-12 (W6-5).

### 2026-12-11: W5's C2.2 routing made 16-token appends 6.0–9.5% slower
- Evidence: W5 speed check against pre-W5, paired, 3 rounds: 16-token appends took 1.060× the time at 4K and 1.095× at 32K. C2.2 sends every pass of 16 rows or fewer to SKINNY, whose 16-row passes cost 13.9–17.5× one row.
- Consequence: the maintainer kept C2.2 and had the banked R = 4 row groups and shuffle tree ported (DynamisMLKernels #15). 16-token appends then took 0.599× pre-W5's time at 4K and 0.756× at 32K.
- Record: W5 report (Speed 1–2); W5 speed check and final campaign (2026-12-11).

### 2026-12-11: W5's defaults raise decode 7–9% over pre-W5
- Evidence: paired, 3 rounds per depth: decode 1.071× at 4K and 1.076× at 32K in the speed check; generate() 1.085× and 1.090× in the final campaign, which ran the unfixed port and so slightly understates them. Prompt processing 1.049× and 1.199×.
- Consequence: the W5 defaults (C2.4 and C2.5 attention, C2.2 routing, device sampling) go to the maintainer's gate review in ExpressoInference #20.
- Record: W5 report (Speed); W5 speed check and final campaign (2026-12-11).

### 2026-12-11: Fast exact mode costs 2–7% of decode and is 2.7–3.4× slower on prompts
- Evidence: fast exact against default, paired, 5 rounds: decode 0.928× at 4K and 0.976× at 32K (bar 0.85×); prompt throughput 0.368× and 0.295×, i.e. 2.7× and 3.4× slower; appends of 1–16 tokens 1.01–1.08× the time.
- Consequence: D8's 15% decode bar is met at both depths, so fast exact can carry the cross-device claim; its prompt cost is published, not gated (D8).
- Record: D8 campaign (2026-12-11); W5 report (Gates).

### 2026-12-11: A matrix-unit GEMV can match a single-row kernel at 1 row (hypothesis disproved)
- Evidence: in our harness, MLX's matrix-unit `qmv_mma` at 1 row takes 1.47× (q/o), 1.61× (up/gate) and 1.39× (down) the time of its single-row `qmv_fast`. Our prototype adds a separate 1.36–1.41× port gap; our compile settings cost nothing (1.00–1.03×).
- Consequence: D9: GEMV choice by configuration, never by load. Single-stream decode runs a fixed-order 1-row kernel brought to `qmv_fast` level; amended the same day, the matrix-unit kernel serves only reliably multi-row configurations (batching, Phase 7; drafter speculation, Phase 9), and prompt lookup (Phase 4) stays scalar. The prototype is parked until Phase 4.
- Record: matrix-unit SKINNY prototype notes (MLX reference in our harness); Phase 2a design D9.

### 2026-12-11: A top-1,024 cap on top-p rarely binds at common settings
- Evidence: 1,000 decode steps after the 4K prompt (trajectory drawn at T 0.7, top-p 0.9): the cap binds on at most 1% of steps at T ≤ 1.0 and p ≤ 0.95, on 10.7% at T 1.0 / p 0.99, 4.6–51% at T 1.2 and 56–100% at T ≥ 1.5; after the 32K prompt, never through T 1.2. A trajectory drawn at T 1 over the full vocabulary drifted into near-random text, where it bound on 19.2% at T 1.0 / p 0.95.
- Consequence: the maintainer kept the cap: top-p without top-k is computed over the 1,024 most likely tokens, with this table in C2.7.
- Record: W4 report (the top-p cap); cap probes at T 0.7 and T 1; Phase 2a design C2.7.

### 2026-12-11: FP16 reconstruction beats TILED GEMM from 17 rows at equal accuracy
- Evidence: GEMM-only over 8K (2026-12-10): −28% at 17 rows, −29% at 32, −31% at 64, −48% at 128, −51% at 256. llama.cpp gates at 17–256-row appends over 8K and 32K: 20/20 cells pass, worst KL 1.06e-4 against TILED's 1.02e-4, top-1 10/10 in both.
- Consequence: D6: default-tier prefill-form passes of 17–511 rows reconstruct; engine appends of 17–256 rows then took 0.52–0.80× the time. D7: reconstruction becomes the default prefill precision, after it repeated bit for bit across processes; TILED moves to fast exact.
- Record: W3 notes §15; overnight record 2026-12-11, step 2; D6 campaign and D7 repeatability check (2026-12-11).

### 2026-12-11: MLX runs closest to its floor (86.1% at 4K), and its 1-row GEMV streams 430–475 GB/s against our ~250
- Evidence: Llama 3.0 8B Q4_K_M at 4K: MLX 90.59 tok/s (86.1% of floor), Magnitude 84.10 (81.7%), llama.cpp b12977 78.54 (80.9%); none reaches the 90% that would have made Magnitude the anchor. MLX's Q4 GEMV: 432 GB/s at 4096×4096 as a dependent chain, 475 per GEMV in up→down pairs, 440–470 at 1 row in our harness; ours 244–342 single-row cold.
- Consequence: Phase 3 anchors on MLX: its kernel structure, not its dequantization; Magnitude is the fusion reference (the maintainer). The parity target moves to MLX: Phase 3's gate is ≥ 85% of our floor, ≥ 82 tok/s at 4K and ≥ 47.5 at 32K, with llama.cpp parity an intermediate checkpoint.
- Record: Part B anchor survey; overnight record 2026-12-11, step 3 (MLX dependent chain); matrix-unit SKINNY prototype notes (MLX reference).

### 2026-12-11: Warm-cache kernel timings exceed the DRAM rate
- Evidence: Part B, 4096×4096 Q4 GEMV at 1 row: MLX 1,010–1,013 GB/s warm against 503–512 cold; llama.cpp 463 warm against 389 cold. The measured DRAM stream read is 498.7 GB/s, so warm rates come from the system cache.
- Consequence: per-kernel comparisons cycle at least 256 MiB of distinct weight copies so no call finds its weights cached, and the Phase 3 anchor uses cold rates.
- Record: Part B anchor survey (per-kernel phase) and its preparation notes.

### 2026-12-11: The 4K decode step's largest losses are Q/K/V/O GEMVs at ~250 GB/s and 1.5 ms of norm and RoPE dispatches
- Evidence: ablation of the 14.81 ms/token step at 4K: FFN GEMVs 7.56 ms (about 450 GB/s), Q/K/V/O 3.03 ms (about 250 GB/s), attention + KV write 2.12 ms, norms + RoPE 1.51 ms (128 dispatches of about 12 µs), head + download 1.12 ms; the parts over-count by 0.52 ms.
- Consequence: Phase 3 order (the maintainer): a fused QKV and MLX-structured small-shape GEMV (target about 450 GB/s), then norms and RoPE folded into neighbouring kernels with C2.3's rounding, then attention's in-engine gap.
- Record: overnight record 2026-12-11, step 7; `docs/roadmap.md` (Phase 3, Order).

### 2026-12-11: C2.4's in-engine overhead is dispatch latency (hypothesis disproved)
- Evidence: standalone C2.4, 1 row, chained against independent: 34.0 against 34.7 µs at 4K, 275 against 281 µs at 32K. Rotating through 32 layers' KV adds about 8 µs at 4K. In the engine, attention + KV write takes 67 µs/layer at 4K and 329 at 32K, still 25 and 51 µs/layer above standalone rotating and chained.
- Consequence: the gap grows with depth and stays in Phase 3, profiled per dispatch (Instruments) as the third item in its order.
- Record: overnight record 2026-12-11, steps 6a–6c; `docs/roadmap.md` (Phase 3, Pre-work).

### 2026-12-11: metal-flash-attention can't be timed: it needs private Metal intrinsics
- Evidence: its generated kernel calls `__metal_simdgroup_async_copy_2d` and `__metal_wait_simdgroup_events`, which macOS 27's Metal compiler no longer declares. Replacing its async copies with plain loads would change what is measured.
- Consequence: dropped from the reference list (the maintainer).
- Record: overnight record 2026-12-11, step 8.

### 2026-12-10: Multi-row SKINNY cost is per-row compute, not weight reads
- Evidence: rows-per-load prototype: 2 rows cost 1.21–1.32× one row, but each further row adds about half a 1-row call (4 rows 2.0–2.3×, 8 rows 4.3–4.6×). R = 4 is best: 16 rows at 5.9–8.3× one row, against 13.9–17.5× today. The scalar ceiling is about 2.2× at 8 rows (llama.cpp's `mul_mv_ext`: 2.13× in Part B).
- Consequence: R = 4 and, on 2026-12-11, a shuffle-tree variant (−4% to −21%) were banked; the maintainer stopped scalar SKINNY tuning in favour of a matrix-unit prototype. W5 later ported both (DynamisMLKernels #15).
- Record: W3 notes §17–18; SKINNY rows probe; overnight record 2026-12-11, step 4.

### 2026-12-10: The first timed cell in a process is unreliable
- Evidence: cliff check at 32K: the first cell each process timed (16 rows, one pass) flipped between 251 and 270 ms, while the identical 16-row-pass cell held 251–254 ms in all four processes.
- Consequence: the maintainer's rule: discard the first timed cell in every process; later probes and campaigns do.
- Record: W3 notes §11 (cliff check).

### 2026-12-10: C2.5 slows 17- and 32-row appends; AttentionF16 stays faster up to 48 rows
- Evidence: W3 gate campaign: 17- and 32-row appends +5.0% / +3.9% over 8K and +16.5% / +12.9% over 32K. MLX's kernel gives a short pass 32 threadgroups that each walk every key; AttentionF16 splits keys over about 256. At 48 rows C2.5 takes 1.15× AttentionF16's time, at 49 rows 0.70–0.72× (8K and 32K).
- Consequence: the maintainer's rule: segments of 17–48 rows keep AttentionF16 and C2.5 runs above 48, keyed on the segment's own row count (C2.2 amended). Re-gate: 17 and 32 rows within ±1% paired with identical bits; 64 rows −3.4% (8K) and −9.5% (32K).
- Record: W3 notes §8, §12, §16; W3 report.

### 2026-12-10: The 16→17-row cliff is TILED padding every pass to 64 rows, plus C2.5 attention at 32K
- Evidence: 16 → 17 rows adds 54 ms (+25%) over 8K and 119 ms (+47%) over 32K. GEMM adds 46 ms at both (17–64 rows cost 231–255 ms GEMM-only); attention 7 ms and 73 ms. 16-row SKINNY passes are linear, about 185 ms each, so splitting into them wins only at 17 rows (crossover about 19–20).
- Consequence: no 16-row-pass amendment; the work moved to cheaper GEMMs above 16 rows: the reconstruction measurement (D6) and multi-row SKINNY.
- Record: W3 notes §11 (cliff check).

### 2026-12-10: 8-row C2.5 tiles recover short-append speed (hypothesis disproved)
- Evidence: bit-identical but slower than 32-row tiles in every cell: 17 rows over 8K 1,096 against 1,062 µs (AttentionF16 668); 32 rows over 32K 4,596 against 4,005 µs (AttentionF16 2,769). More threadgroups don't shorten each one's walk over every key.
- Consequence: the 8-row entries were removed; short appends are routed instead (entry above).
- Record: W3 notes §9.

### 2026-12-10: The software exp costs MLX's prefill kernel 5.6–8.8% and buys nothing in default mode
- Evidence: MLX's kernel forked under our rules, variants interleaved: contraction off ≈0%, precise exp2 ≈0%, software exp +5.6% to +8.8% per cell (+6.1% at the 32K chunk). Projected 32K prompt: 468 tok/s with the precise exp2, 457 with the software exp (+4.0% against +1.5% over the 450 bar).
- Consequence: D5 amended (the maintainer): the software exp only where a mode promises cross-device identity (C2.4, C2.7, C2.8); C2.5 default mode, already device-specific through matrix units (D1), uses the precise hardware exp2.
- Record: W3 notes §3, §4, §6.

### 2026-12-10: Prefill attention is limited by K/V re-reads, so GQA packing would help (hypothesis disproved)
- Evidence: MLX's kernel forked into our harness, 512-row chunks, 2–32 KV heads interleaved: 10.1–12.0 TFLOPS across 4K–32K keys with no knee. 4 MB and 537 MB of K/V per layer run at the same rate.
- Consequence: the GQA-packed C2.5 variant was dropped (the maintainer).
- Record: W3 notes §5.

### 2026-12-10: MLX's own harness carries about ±12% clock-state noise
- Evidence: a drift reference cell (8 KV heads, 4K keys, measured 12 times) moved between 10.5 and 13.3 TFLOPS. Cells landed on a few discrete levels (about 10.5, 11.3, 12.5 and 13.3) and each passed the 1% rule. MLX's apparent falloff past 16K keys came from these states.
- Consequence: MLX kernels are judged as forks timed in our harness, not by MLX's own timings.
- Record: W3 notes §1 and §5.

### 2026-12-10: MLX's prefill attention is the fastest of the three engines
- Evidence: causal TFLOPS at 512 rows over 4K keys: MLX 12.9–13.3, llama.cpp b12977 8.1 stock and 7.5 under our compile settings, AttentionF16 7.1. Over 32K: MLX 11.6–12.3, llama.cpp 8.1 / 7.5, AttentionF16 7.0.
- Consequence: MLX's steel attention (v0.32.5, MIT) became C2.5 (the maintainer). W3 gate: 32K prompt 381.4 → 459.9 tok/s (+20.6%, bar 450), 4K +4.9%.
- Record: W3 notes §1–2 (anchor campaign); W3 report.

### 2026-12-10: A fixed 32K primer doesn't absorb the 4K→32K transition
- Evidence: W2 campaign: after the discarded primer, both arms drifted up about 8% over the first three 32K rounds (AttentionF16 35.5 → 38.6 tok/s, C2.4 38.9 → 41.8). ABBA pairing kept every pair within 1.084–1.093.
- Consequence: a stability warm-up replaces the primer (the maintainer): discard rounds until two consecutive rounds agree within 1%, and record the count per context.
- Record: W2 report (Benchmark validity); W2 decode-step campaign.

### 2026-12-10: Decode attention for 8 rows costs 4.15× one row at 32K
- Evidence: C2.4 alone: 8 rows 4.15× one row's time and 16 rows 7.1× at 32K; 4 rows 2.5× at 4K. llama.cpp's structure shows the same.
- Consequence: recorded for Phase 4 (the maintainer): the ≤ 1.1× verify-cost gate needs a shared-read multi-row kernel, or adaptive drafting that turns off at long context.
- Record: W2 report (Speed); `docs/roadmap.md` (Phase 4, Risks).

### 2026-12-10: C2.4 decode attention speeds engine decode 7.2% at 4K and 9.0% at 32K
- Evidence: ABBA, 6 fresh processes per arm and depth: 60.64 → 65.00 tok/s at 4K (paired 1.068–1.079), 38.19 → 41.62 at 32K (paired 1.084–1.093). Profiled attention time −26.5% and −12.2%; the llama.cpp gates pass.
- Consequence: DynamisMLKernels #9 merged; the engine ran C2.4 behind `-Dexpresso.attention=c24` (ExpressoInference #14) until W5 made it the default.
- Record: W2 decode-step campaign (2026-12-10); W2 report.

### 2026-12-10: Harness method alone moves kernel ratios by up to 1.5×
- Evidence: the adopted C2.4 kernel measured 0.92–1.49× of llama.cpp's own `test-backend-ops` figures depending only on submission method: bursty or synchronous submissions let the clocks drop, and long sustained runs throttle. A same-harness A/B against the stripped llama.cpp structure gave 0.94–1.05 in all 8 cells.
- Consequence: adaptation costs are judged by a same-harness A/B against a stripped reference; ratios across harnesses carry a method caveat.
- Record: W2 design notes §15 (results of the night of 2026-12-10); W2 report (Benchmark validity).

### 2026-12-09: llama.cpp's fixed-order decode attention is row-invariant (hypothesis disproved; pinning NE = 2 fixes it)
- Evidence: in the fixed-order fork, 11,455–14,144 of 16,384 outputs differed between 4-row passes and rows alone: the tuning table picks lanes per key (NE) by row count and GPU family. With NE pinned, 0 differ. NE = 2 runs 1 row at 34.3 µs (4K) and 288 µs (32K), equal to the best; multi-row is 12–18% behind the tuned reference at 32K; FP64 error stays at a few u.
- Consequence: C2.4 fixes NE = 2 for every row count and device (the maintainer); 2a's multi-row acceptance becomes "measured and recorded".
- Record: W2 design notes §14–15.

### 2026-12-09: Anchoring on llama.cpp beat first-principles design: a fixed order costs its kernel 0–2%
- Evidence: three first-principles rounds gave exact kernels at 2.9–17× and 2–6× today's paths, then about 1.07–1.1× at 1 row; the derived C2.4 ran 1.5–3.1× llama.cpp's kernel. llama.cpp's vec kernel with its four hardware-order sums replaced by fixed trees ran 0.98–1.02× the original (one outlier at 1.10).
- Consequence: method changed to anchor-and-fork (the maintainer): C2.4 adopts llama.cpp's vec-kernel arithmetic with fixed trees, and later kernels start from a timed reference.
- Record: W2 design notes §10–13.

### 2026-12-09: Pipelining the shuffle speeds up the paired GEMV mapping (hypothesis disproved)
- Evidence: W1 campaign 3 at 4K against 0.1.x: paired −1.0% decode, pipelined −1.8%, so pipelined was 0.8% slower where a gain of over 1% was required. The loss sits in SKINNY, the kernel with the most live state per thread.
- Consequence: paired ships on 32-wide-SIMD devices and 16 × 1 elsewhere (DynamisMLKernels #7); 4K decode is 0.5–1.3% below 0.1.x.
- Record: W1 report (Speed).

### 2026-12-09: The first 32K run after a block of 4K runs is about 50% slow
- Evidence: W1 campaigns 1–2: every kernel ran +47–58% slow in that run, 3 of 3 times; later 32K runs in the same block were normal.
- Consequence: the maintainer's rule: a run whose canary kernels (ones the experiment doesn't change) deviate over 5% from their per-depth median is invalid; a discarded 32K primer precedes each 32K block; the effect is a Phase 2b diagnostic.
- Record: W1 report (Benchmark validity); Phase 2a design (C2.1 campaigns 1–3).

### 2026-12-09: A pairwise in-unit sum rescues the 8-accumulator GEMV order (hypothesis disproved)
- Evidence: at k = 4096, 8 accumulators sit at 0.490× the sequential chain's mean error (bar 0.5×); the pairwise in-unit sum gives 0.489×. Each lane's chain across units dominates, so error follows the accumulator count, not the thread count.
- Consequence: C2.1 uses 16 accumulators (0.434× / 0.326× mean / max at k = 4096, 0.309× / 0.235× at k = 14336), and the thread mapping stays outside the contract (the maintainer).
- Record: W1 report (Admission); Phase 2a design §3c and order-check candidates table.

### 2026-12-09: KV pool placement sets 32K attention speed (hypothesis disproved)
- Evidence: re-allocating the 32K KV pool 12 times in one process: attention-only steps 11.20–11.26 ms (0.5% spread). 8 full engine reloads in one JVM: 24.44–24.98 GPU ms/token (2.9%), the same spread as separate processes; the rare slow state didn't appear in 20 runs.
- Consequence: Phase 2b's segment design takes no pre-touching or early reservation on this evidence; since the spread follows each reload, 2b records the 32K reload spread before and after removing scratch allocation.
- Record: Phase 1 KV placement probe (2026-12-09); `docs/roadmap.md` (Phase 2b).

### 2026-12-09: Some fresh 32K processes run 3–7% slow for their whole life, whatever ran before them
- Evidence: 22 cooled 32K processes: 18 at 24.53–25.30 GPU ms/token, 4 at 25.85–26.69 (7.8% spread, 2.9% without them), each slow in all four cycles. ABBA: medians 37.99 tok/s after a 4K run, 38.09 after a 32K run. Cooled runs were slower than back-to-back ones (38.09 against 38.78).
- Consequence: the maintainer closed Phase 1 and moved the 32K spread (5.92%) and smooth-fit criteria to Phase 2b's gate; 32K comparisons need a stated protocol (ABBA, several processes per arm, medians).
- Record: Phase 1 diagnostics, `bench/results/2026-12-09-m4max/diagnostics/`; overnight record 2026-12-09 §A2.

### 2026-12-09: Phase 1 baseline: decode at 64–68% of the memory floor, against 81–85% for llama.cpp and MLX
- Evidence: ours 61.5 tok/s (63.6% of floor) at 4K and 38.0 (68.0%) at 32K; llama.cpp b12977 78.4 (81.2%) and 47.3 (84.6%); MLX 0.32.5 88.9 (85.0%) and 49.8 (85.1%). Floors use a measured 498.7 GB/s.
- Consequence: Phase 1 closed (the maintainer, 2026-12-09); later speed gates are stated in tok/s against this record.
- Record: Phase 1 campaign 2, `bench/results/2026-12-09-m4max/` (ExpressoInference PR #5).

### 2026-12-08: DynamisGPU 2.0 slowed 32K decode by 3% (hypothesis disproved: mostly thermal throttling)
- Evidence: back-to-back campaign 4 showed 32K decode 2.96% slower on 2.0 (31.91 against 32.88 tok/s). Per-dispatch profiles found the same 1.17.1 build 18% slower in a later run, every kernel moving together. With a 90 s idle before each run (campaign 7), the gap was about 0.8% over three clean pairs.
- Consequence: every timing run since starts after a 90 s idle, and a cold first pair is discarded; no kernel release was made for the residual.
- Record: 32K regression study (campaigns 4–7).

### 2026-12-08: CI jobs on the benchmark machine slow timing runs
- Evidence: in the 32K regression study's campaign 5, two runs that overlapped CI builds decoded at 25.6 and 27.6 tok/s; the same build without overlap ran 31.7–32.7. The GPU lock keeps CI off the GPU, not off the CPU.
- Consequence: `bench/run.py` marks a run invalid when a runner job overlapped it or its idle (ExpressoInference PR #5); campaign drivers wait while CI runs and repeat a run that CI started during (the maintainer, 2026-12-11).
- Record: 32K regression study (campaign 5); overnight record 2026-12-09 §A4.
