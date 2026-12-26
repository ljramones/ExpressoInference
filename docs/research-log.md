# ExpressoInference research log

What the measurements found, newest first, with the key numbers, what each finding changed and where its data lives; the phase reports hold the detail. Add an entry whenever a finding changes a decision or disproves an assumption, negative results included, and review the log at each phase gate. Unless an entry says otherwise, figures come from the 40-core Apple M4 Max running Llama 3.1 8B Instruct Q4_K_M, and decision ids (D1–D9) and contract items (C2.1–C2.8) are those of the Phase 2a design (contract v2).

### 2026-12-14: Capping the threadgroups each core holds makes the fused up+gate GEMV 3.57% faster, bit-identical, because the groups in flight span a narrower address range (design rationale; corrects the 525.7 GB/s entry below)
- Evidence: Phase 3 item C. The fused up+gate kernel (2 × 14,336 × 4,096 Q4_K) was tried against the 525.7 GB/s read
  pattern. Timing used command-buffer timestamps, unprofiled, cold buffers, with the display off.
  - **What makes the read pattern fast.** A read harness over 128 MiB cold buffers, 30 interleaved rounds:
    - **Bytes per thread decide, not bytes per group.** At 1.6 sixteen-byte loads per thread, blocks of 1.6, 6.4 and
      25.6 KB per group all read 523–527 GB/s. At 6.4 loads per thread the rate is 510.8; at 25.6, 499.6.
    - **The 525.7 pattern itself issues ~1.6 loads per thread.** Its 4-deep unrolled loop never runs.
    - **The address span in flight matters; the order inside it doesn't.**
      - Reversing the group order, or shuffling it inside 416 KB windows, costs nothing (526.0, 525.7).
      - Shuffling inside 6.6 MB windows costs 7% (490.4).
      - Placing consecutive groups ~4 MB apart costs 10% (472.0).
    - **Second-order effects:**
      - 1–8 concurrent streams per group cost under 1%.
      - Each dispatch costs ~3 µs beyond its bytes, which is 2.3% of one 66 MB up+gate call.
      - Below ~0.4 loads per thread, thread launch limits the rate (378–381 GB/s).
    - **Window E's 500 GB/s over 4 GiB came from its 210 KB blocks, not from the single dispatch.** With 6.4 KB blocks,
      the same 4 GiB dispatch reaches 529.7.
    - **The same ordering held in a declared timing window (18:00):**
      - 6.4 KB blocks 520.7;
      - shuffled within 6.6 MB, 489.0;
      - groups 4 MB apart, 470.9.
  - **The cap curve, same harness, same window:**
    - The shipped kernel (8 outputs per 256-thread group, group-memory tree) reads at 490.2 GB/s.
    - One output per 32-thread group, with its tree in a group-memory array larger than it needs, caps the groups each
      core holds. The rate by array size:
      - 1,024–2,048 B: 495.4–497.4 GB/s;
      - 3,072–4,096 B: 506.9–508.9;
      - 5,120 B: 504.2;
      - 6,144, 8,192 and 16,384 B: 490.0, 453.1 and 305.2.
    - Without the array (a shuffle tree), the same mapping reads 495.3.
    - Two outputs per 64-thread group peak at 507.4–508.4 (7,168–8,192 B).
    - The reading: a moderate cap keeps the groups in flight on a narrower range of the weights, as in the read-pattern
      results; too tight a cap starves the memory system. The address span itself isn't measured.
  - **In DMK** (300 interleaved rounds; 32 cold weight copies, 2.11 GB):
    - g1c (one output per 32-thread group, a 4 KiB array) takes 132.18 µs per call against the shipped kernel's 137.39
      (499.8 against 480.8 GB/s). That is a per-round ratio of 0.9643 (p10–p90 0.9440–0.9845), 3.57% faster.
    - g2c (two outputs, an 8 KiB array) is 3.45% faster, g2 (two outputs, no cap) 0.95%; the A/A control is −0.04%.
    - Every arm's outputs are bit-identical to the shipped kernel's (0 of 14,336 differ). Only the thread mapping
      changes; C2.1's sums and the epilogue don't.
- Consequence:
  - **g1c is the fused up+gate default in DMK** (the pre-registered 1% rule; the shipped kernel stays selectable as
    `base`).
  - **g2 is dropped:** it falls under 1%, and its p90 is above 1.
  - **In-engine projection:** ~0.14 ms per token (5.2 µs × 32 layers × 0.85), until the integrated build is measured.
  - **Correction to the 525.7 GB/s entry (2026-12-14, below):** the pattern has ~1.6 loads per thread in flight, not
    four.
  - **For GEMV design on this GPU:** the read rate follows loads per thread and the address range the resident groups
    cover. Occupancy can be too high as well as too low.
- Record: `phase3/upgate-2026-12-14/` (part-a-read-patterns.md, harness-all-r30.txt, window-1/harness-window.txt,
  window-1/upgate-ab.txt); DMK `3741925` (the variants), `358da5c` (g1c the default).

### 2026-12-14: Sharing each K/V load across a KV head's four query heads makes C2.4 decode attention slower in both mappings tried (negative result; Phase 3 doesn't integrate it)
- Evidence: C2.4's decode kernel against two shared-read mappings, both bit-identical to it.
  - **Method:** one query row, unprofiled, KV cold (≥ 256 MiB cycled), arms interleaved, two processes per mapping,
    display off, in declared windows. ms per token = µs per layer × 32. The engine's 4K and 32K decode windows center
    on 4,352 and 33,024 keys.
  - **kv4** (one threadgroup per row and KV head; each SIMD group serves the 4 query heads in turn) is slower at every
    depth. It is slower by 0.98 ms per token at 1,280 keys, 1.13 at 4,352, 1.89 at 8,448, 3.16 at 16,640 and 5.51 at
    33,024. The same-bits control stays within −0.06 to +0.04 ms per token.
  - **kvg4, MLX's shape** (one SIMD group per query head and stream; a KV head's 4 query heads share one threadgroup and
    ~13 KB of group memory; the one-row code is unchanged) is faster only at 1,280 keys (+0.027 ms).
    - It is slower by 0.26 ms per token at 4,352 keys (IQR 0.25–0.26), 0.48 at 8,448, 1.27 at 16,640 and 2.46 at
      33,024.
    - The 33,024-key figure is noisy: the two processes gave 0.81 and 4.74.
  - **Why kv4 loses: residency and serialized chains.**
    - A residency probe (device atomics, no timing) counts the SIMD groups in flight at once. At NSG 4, kv4 has 960
      against the current kernel's 2,496; at NSG 1, 256 against 940. That is 2.6–3.7× fewer.
    - Each kv4 SIMD group runs its four heads' chains one after another, so the chains are 4× longer.
  - **Why there was little to win:**
    - The K/V re-reads that the shared read removes were mostly L2/SLC hits already.
    - At 32K, C2.4 already reads near the ceiling: 435 GB/s in the 2b depth sweep (profiled; the 2026-12-13 entry)
      and 442 cold at 8,448 keys, against the 498.7 GB/s floor.
    - kvg4 restores residency (3,088 SIMD groups in flight at NSG 4) and is still slower. Why it loses, rather than
      breaking even, isn't isolated.
  - **The exp on the shared kernels:** its bound is 0.094 / 0.067 ms per token at 4K / 32K for kv4, and 0.090 / 0.11
    for kvg4.
- Consequence:
  - The shared KV read closes as a negative result.
  - The route stays in DMK, off by default (`-Ddynamismlkernels.attention.sharedKv=off|rows|groups`), and is not
    integrated. The conformance suite keeps running both mappings.
  - The caveat in the exp entry below no longer applies: no shared-read kernel ships, so the faster exp isn't built.
- Record: `phase3/shared-kv-2026-12-14/` (speed-window/summary.md, speed-window-v2/summary.md,
  residency/c24-residency.txt); the cold read rates in `phase3/c24-short-context-case.md` (section 6); DMK `9ed6557`
  (kv4), `b07b039` (off by default), `9e9adab` (kvg4), `c46c12e` (the residency probe).

### 2026-12-14: Between its producer and consumer, the one-row SKINNY keeps its standalone saving: 0.84–1.15 of it in the first window (the 0.85 planning figure stays)
- Evidence: the level-2 test (Phase 3 design note, section 17).
  - **Method:** each one-row SKINNY family is timed in a producer → GEMV → consumer sequence. Unprofiled, cold weights
    (≥ 256 MiB of copies cycled), 1,000 repetitions, every arm bit-identical.
  - **The families:**
    - q|k|v: Q4_K 6,144 × 4,096, norm → q|k|v → RoPE;
    - o: Q4_K 4,096 × 4,096, reduce → o → residual;
    - the head: Q6_K 128,256 × 4,096, final norm → head → sampler.
  - **Transfer** = the saving in sequence ÷ the standalone saving, both against the generic SKINNY. The standalone
    saving comes from two measures: paired per-repetition differences, and the shapes sweep (route on minus off).
  - **The one-row entry, first window (15:50):**
    - in sequence it saves 6.96 µs per call on q|k|v, 5.42 on o and 127.88 on the head;
    - transfer, paired / shapes: q|k|v 1.09 / 0.91, o 1.10 / 1.15, the head 1.00 / 0.84.
  - **The geometry entry, second window (17:51).** This entry uses llama.cpp's launch geometry: 64-thread groups, n / 4
    of them, the fixed tree as shuffles.
    - In sequence it saves 8.75 µs per call on q|k|v, 8.21 on o and 120.00 on the head. Standalone (paired), it saves
      8.06, 6.92 and 119.27.
    - Transfer, paired / shapes: q|k|v 1.09 / 1.03, o 1.19 / 1.13, the head 1.01 / 0.36.
    - The one-row entry, re-measured in the same window, saves 7.71, 5.96 and 126.62 µs in sequence. Its transfer is
      1.14 / 1.14, 1.22 / 1.27 and 1.01 / 0.40.
  - **The head's shapes ratios in the second window (0.36, 0.40)** rest on one generic head reading of 1,234.87 µs in
    the sweep, against a paired generic median of 1,056.38. The paired ratio is 1.01 for both entries.
  - **Across both windows:** the paired transfer is 1.00–1.22. Leaving out that outlier, the shapes ratios run
    0.84–1.27. The saving doesn't shrink in sequence.
  - **Geometry against the one-row entry, in sequence:** 1.04 µs more saved per q|k|v call and 2.25 per o call, and
    6.62 less on the head.
- Consequence:
  - 0.85, measured in the engine (ladder S1, the transfer entry below), stays the planning figure for GEMV-type
    savings. The level-2 results support ~0.85–1.0, and 0.85 is the conservative end.
  - The geometry entry goes into the integrated Phase 3 build, projected at ~0.10 ms per token over the one-row entry
    at transfer ~1. Its in-engine figure comes from the integrated ladder.
  - Routing the head back to the 256-thread entry (~7 µs per token) is a follow-up only if that ladder shows it.
- Record: `phase3/standalone-window-2026-12-14/skinny/level2-collated.md`;
  `phase3/standalone-window-2026-12-14b/skinny-geometry/` (level2-collated.md, level2/level2-report.txt,
  shapes-off/run.log); DMK `9adeb3c` (Level2Probe), `ef59bb7` (the geometry entry).

### 2026-12-14: A passed fence doesn't mean DynamisGPU has retired the submission, so the sampler ring could throw and close the model under pipelined decode (assumption disproved; fixed)
- Evidence: an analysis of the Phase 3 pipelined builds, then three tests with and without a fix.
  - **The assumption.** Since 2b, the Sampler's ring reused a slot once its fence had passed. The fence is an
    MTLSharedEvent signal encoded before commit.
  - **Why it fails.**
    - DynamisGPU lets a buffer be mapped only after it has retired the submission that used it, and it retires a
      submission only when it polls Metal's Completed status. The fence passes before that.
    - If a host stall of at least one step's GPU time (14–23 ms: GC, descheduling, a cold JIT) ends in that gap, the
      next draw's `map()` throws `ComputeException(INVALID_ARGUMENT)`, and `generate()` closes the model.
    - It isn't a GPU data race: once the fence passes, the GPU is done with the buffer.
    - Vulkan has the same shape: the timeline semaphore and the VkFence are separate signals.
  - **Exposure:** only builds with pipelined decode (the Phase 3 branches). 0.2.0 has no ring, and engine main awaits
    every step.
  - **T1** (deterministic, no GPU): before the fix, 2 of 2 cases fail at the second draw with "Buffer has
    recorded/in-flight GPU work or an active mapping". After it, 3 of 3 pass.
  - **T2** (DMK stress, many encodes in flight: 8 phases × 2,000 draws × 3 repeats, 48,000 draws per backend):
    - Metal and MoltenVK each ran 25 tests with 0 failures.
    - The ring skipped 4,757 slots (Metal) and 3,658 (MoltenVK) whose fence had passed before retirement.
    - When the host acted on the fence signal, 999–1,000 of 2,000 draws on Metal and 978–988 on MoltenVK met an
      unretired slot. The window is open at every signal.
    - The tokens equal the CPU twin's, and repeats are byte-identical.
  - **T3** (the engine's pipelined decode on the real checkpoint). A test hook waits on the in-flight step's fence to
    force the exposure.
    - 2,466 skips in 4,910 hook waits; in a fresh JVM, 390 in 782.
    - Every case is bit-identical to its unpipelined reference (tokens, session length, next-turn logits), and the
      model stays open.
- Consequence:
  - **The fix (DMK `f70f44e`):**
    - A slot is reused only after DynamisGPU has retired its last submission. The fence stays as a pre-filter.
    - Only the runtime's "unretired" refusal reads as "not free"; any other map failure propagates.
    - `RingStats` gains `skipped`.
    - Bits and command order are unchanged, and the change is Java only. The four frozen captures pass with it (28 of
      28 files identical).
  - **Every other host-written per-step buffer in pipelined decode** is listed in the gate evidence with why it's safe:
    - positions are staged through `encoder.upload`;
    - the KV page table is written only when the page list grows, and the drain rule awaits the step in flight first;
    - the rest are fresh, staged or GPU-only.
  - **The rule:** reuse a host-written buffer only once the runtime has released it, never on a fence alone.
  - **DynamisGPU's next release:** a non-throwing `GpuBuffer.idle()` (map's precondition) and javadoc on `map()`. The
    Sampler then drops its exception probe.
- Record: `phase3/sampler-race-2026-12-14.md`; `phase3/sampler-fix-2026-12-14/` (t1-before.log, B-metal.log,
  C-moltenvk.log, G-t3.log, H-t3-fresh.log); `phase3/bits-sampler-2026-12-14.out`; `phase3/gate-evidence-phase3.md`;
  DMK `f70f44e`; EI `951500b` (T3, test-only).

### 2026-12-14: The 4K slow state didn't appear under a cool-down protocol, with or without a profiled cycle first (0 of 50 against 0 of 50), and is attributed to heat history pending a sustained-load test (hypothesis not supported; the qualification protocol changed)
- Evidence: the slow-state probe on the fast-norm build, one window (14:17–15:44).
  - **The probe's conditions:**
    - 25 fresh processes in a seeded order;
    - a 90 s cool-down before each, with the display off for every measured run;
    - CI runners stopped, AC power and High Power mode.
  - **Tokens:** all 147 requests at 4K drew their reference tokens.
  - **Before the probe** (no per-process cool-down):
    - 12 of 63 4K requests decoded in a slow state, at ×1.15–1.21 GPU time per step from the first token through the
      128th. That held in every campaign but one, the overnight baselines (0 of 6).
    - Ladders N and S1 had 10 of 20.
    - Each of those requests followed a profiled decode() and generate() cycle in the same process, which made the
      cycle the leading suspect.
    - At 32K none were slow, and llama.cpp and MLX showed one state in every run.
  - **The key comparison:**
    - CTRL.p, BenchRun's order (the profiled cycles, then truncate(0) and the request): 0 of 50 slow (Wilson 0–7%).
    - CTRL.u, the same cycles unprofiled, in JVMs that never profile: 0 of 50 (0–7%).
    - Fisher's exact test gives p = 1.00. A request counts as slow when its GPU ms per step exceeds 1.08 × the depth's
      fast level (13.13 ms).
    - The older reference rule gives 2 of 50 against 0 of 50 (p = 0.49). The two rules agree on 98 of 100 requests.
  - **Across every 4K request:**
    - 1 of 147 was slow (ratio 1.084), 45–60 min into the window, with the thermal flag set.
    - A JVM's first request: 0 of 5 per arm.
    - macmon on or off made no difference (p = 0.50).
    - The fast state ran 13.27 and 13.28 ms per step in the two arms.
  - **llama.cpp and MLX,** fresh processes in the same window: 0 of 6 slow each. llama-bench's median was 78.75 tok/s,
    with a 1.12% spread.
  - **Heat:**
    - In the probe's hot smoke run (GPU at 81–93 °C), even the warmed-up reference generate() cycle ran 11–20% slow.
    - In the window, several processes' reference cycles were the noisy ones (13.1 → 14–15.4 ms), not their requests.
    - The profiled cycles ran ~9% slower than unprofiled ones (14.47 against 13.26 ms per step), as profiling does.
- Consequence:
  - **Profiling isn't shown to cause the slow state.** The pre-registered trigger, "it vanishes without the profiled
    cycle", isn't met.
  - **Earlier request-path figures aren't flagged as contaminated.** They were taken without per-process cool-downs, so
    their slow rates aren't comparable with the new protocol's.
  - **The slow state is attributed to heat history,** pending a sustained-load test: back-to-back requests without
    cool-downs, for all three engines. It is a named Phase 7 follow-up, not a Phase 3 gate item (the maintainer,
    2026-12-14).
  - **The Phase 3 qualification adopts the probe's conditions** (the maintainer, 2026-12-14):
    - a fresh process per run, with one timed request and no warm-up beyond the request path's;
    - no profiled cycle in any timed process;
    - a 90 s cool-down before each process, display off, CI runners stopped, and AC and High Power checked per run;
    - engines interleaved from a recorded seed, N = 15 per engine per depth;
    - one slow rule for every engine (per-step time > 1.08 × that engine's own fast level), with the reference rule
      alongside for ours;
    - per-state medians and slow rates with Wilson intervals.
- Record: `phase3/state-probe-2026-12-14/campaign/` (summary.md, display-check.md, states.csv);
  `phase3/states-2026-12-14/README.md`; `phase3/qualification-protocol-draft-2026-12-14.md`, with the approved
  additions; Phase 3 design note, section 19.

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
