# Whole-context KV compression (KVC)

- **Status (2026-12-23):** planned. Nothing is implemented or measured. The maintainer approved the architecture on
  2026-12-23. No implementation is authorized.
- **Independent:** KVC is a prerequisite of no phase and of no release gate, and no phase is a prerequisite of KVC. It
  doesn't wait for Gemma support (Phase 6), Barista, ANE prefill, LiteRT, hybrid handoff or dynamic tokenization.
- **Objective:** reduce resident KV memory and the KV bytes each decode step reads at long context. Measure the
  trade-off between model quality, prefill cost, decode speed and capacity (how much concurrent work fits on the same
  hardware). The primary use is ordinary single-stream Metal inference.
- **Ownership:**
  - EI owns the cache format, its selection, its lifecycle and its replay semantics.
  - Kernel work (compressed writes, attention over compressed KV in C2.4 and C2.5) is coordinated with
    DynamisMLKernels, which owns `PagedKvCache` and the attention kernels. It needs a contract item of its own, separate
    from contract v2's FP16 KV.
  - Buffer management is coordinated with DynamisGPU. There is no ANE dependency.
- **One owner, one decision:** KVC owns the 8-bit formats G and H and their adoption decision. G is the deferred INT8 KV
  item that "Long context: quantized KV cache" names as its starting point. That track keeps the formats with fewer than
  8 bits on either side (K8/V4, SealKV's K4V4), its dependency on Phase 7 and the open timing decision at Phase 5's
  gate. KVC's results are an input to that decision where they exist, never a condition of it.
- **Formats:** three persistent cache formats, compared under the same model, weights and request.

| Format | Persistent keys and values | Llama 3.1 8B logical bytes per position | Reduction vs FP16 |
|---|---|---:|---:|
| D16 (reference) | FP16 K and V (today's cache) | 131,072 | — |
| G | Symmetric INT8, one FP32 scale per K vector and one per V vector | 67,584 | 48.44% |
| H | Symmetric INT8, one FP32 scale per group of 64 consecutive components, separately for K and V | 69,632 | 46.88% |

- **Basis of the table:** 32 layers, 8 KV heads per layer, 128 components per head, scale bytes included. At 32K the
  logical KV read per generated token is about 4.3, 2.2 and 2.3 GB (the long-context track's basis). Actual
  allocation, padding, page metadata, workspace and peak residency are measured, not assumed.
- **Prefill and decode, for G and for H:** the selected format applies from the first prompt position onward. It covers
  the prompt tokens written during prefill, chunked prefill included, and the generated tokens appended during decode:
  single-token append, speculative verify rows (once Phase 4 exists) and committed generation. No FP16 prompt stays
  behind a compressed tail.
- **Reference arithmetic (the starting point; frozen at KVC-0):**
  - Scales are calculated separately for K and V, for each position, physical KV producer and head (for H, each group
    of 64).
  - Scale = FP32 absolute maximum / 127; scale 1 for an all-zero vector or group; zero point 0; round to nearest, ties
    to even; codes in [−127, 127].
  - Scales are kept with their codes. Appending tokens never changes an earlier scale.
  - **To define before the format freezes:** unsupported dimensions, non-finite inputs, where positional transforms
    (RoPE) apply relative to quantization, and whether the current token's self-attention reads its own K and V
    compressed.
- **Design objective: attention reads compressed KV directly (fused dequantization):**
  - Decode and prefill attention (C2.4, C2.5) read codes and scales from the paged cache and expand values into
    registers or threadgroup memory as they need them. No pass writes an FP16 copy of the cache before attention: that
    would spend much of the bandwidth KVC saves.
  - Compressed writes come directly from the K and V projections.
  - **Accounted separately, per kernel:** scale reads; dequantization arithmetic; temporary storage and workspace;
    register pressure and occupancy; actual memory traffic where it can be measured. Any intermediate materialization
    or staging is charged to the operation that incurs it.
- **Optional research extension: mixed precision by cache owner** (not a milestone, not a prerequisite):
  - ANE-3I's synthetic findings suggest that different cache owners can need very different precision. ANE-3J, a
    proposed research hypothesis only, selects precision per layer or physical KV producer: G where sensitivity is
    lower, H where it is higher, and FP16 kept for particularly sensitive layers or heads.
  - The distribution observed on Gemma is not established for Llama.
  - If studied, the precision map is part of the format's identity: it has its own version and is recorded in receipts
    and compatibility keys.
  - This provision authorizes no implementation and no adoption decision, and adds no prerequisite.
- **Numerical boundary:**
  - **Unchanged:** the FP16 default mode, fast exact mode, contract v2's guarantees and the four frozen 4K/32K captures.
    KVC is off by default.
  - **G and H are lossy candidates.** Each gets its own versioned numerical definition before adoption.
  - **Positions already written:** specify how prefill and decode treat them. Test the same logical sequence across the
    supported chunking, append, speculative commit and rollback paths.
  - **Two separate claims:** repeatability within a format, and agreement with FP16.
  - **No silent substitution:** a compressed cache never replaces a requested exact mode.
- **Three token boundaries, kept distinct** (the ANE studies found that they can differ):
  - **the semantic prompt boundary:** where the request's prompt ends;
  - **the physical prefill-to-decode boundary:** where the engine moves from prefill-form passes to decode steps;
  - **the committed KV boundary:** the last position whose KV is committed; speculative rows not yet accepted are past
    it.
- **Milestones** (future scope and exit evidence; sizes proposed):

| Milestone | Scope and exit evidence | Size |
|---|---|---|
| KVC-0 · Design and numerical contract | Freeze the format definitions, supported shapes, reference arithmetic, the fused-dequantization design and its accounting, workload splits, quality thresholds and performance and capacity decision rules before any candidate is measured. Record the ANE-3G/H/I studies as background. | S |
| KVC-1 · Real-model quality | On EI's Llama 3.1 8B Q4_K_M baseline, compare D16, G and H on identical held-out prompts and continuations. Quantize the prompt as well as the tail. Measure prefill-end and first-token effects, attention drift, logit changes, forced-token agreement and free-generation quality. Keep replays of captured activations apart from full forward passes that carry earlier compression errors forward. | M |
| KVC-2 · Engine integration and correctness | Qualify paged writes and reads, partial pages, growth and forks (2b), eviction, request isolation, cancellation, rollback (`truncate`, and Phase 4's draft rollback once it exists) and reuse. Test the three token boundaries separately: current-token handling (the token's self-attention over its own K and V), the first-token transition, speculative execution, commit and rollback. Codes and scales always move together. The four frozen captures and the other exact-mode regression gates stay in place. | L |
| KVC-3 · Throughput and capacity | Compare matched D16, G and H through the engine at 4K, 32K, 64K and near 128K where supported. Leave room for the generated IDs and report the actual depths. Run on the M4 Max under the current measurement protocol and the shared GPU lock. Throughput: time to first token, prefill throughput, decode tok/s and time per token, with the fused-dequantization accounting. Capacity: actual KV residency and whole-process peak memory at each depth, and how many concurrent sessions fit under the KV ceiling (2b's admission); concurrent throughput once serving capabilities exist (Phase 7's batching, Barista), with no dependency on Phase 7. Report measured baselines apart from projections. | M |
| KVC-4 · Adoption | Decide separately for G and for H: adopt, defer or reject. Record the supported models and backends, quality limits, rollback and the explicit opt-in policy. If prefix caching or batching (Phase 7) is available, qualify those combinations separately before support is advertised. | S |

- **Capacity, logical KV only** (Llama 3.1 8B; K = 1,024 positions):

| Context | D16 | G | H |
|---|---:|---:|---:|
| 4K | 512 MiB | 264 MiB | 272 MiB |
| 32K | 4 GiB | 2.0625 GiB | 2.125 GiB |
| 64K | 8 GiB | 4.125 GiB | 4.25 GiB |
| 128K | 16 GiB | 8.25 GiB | 8.50 GiB |

- **What the capacity table means:** at 128K, four concurrent contexts need 64 GiB of logical KV in D16, 33 GiB in G
  and 34 GiB in H. Actual residency (allocation, padding, page metadata, workspace) is measured in KVC-3. This matters
  for Barista and for later continuous batching.
- **Receipts and reuse:**
  - The execution receipt and the cache compatibility keys record the format and its version, the grouping, the scale
    type, the rounding and the numerical policy, beside the existing model and context identity. New receipt fields
    change the public `Receipt` record.
  - Incompatible prefix pages are refused. Fresh and reused executions are verified under the declared mode.
  - Serving-capacity claims need measured whole-process memory under concurrent workloads.
- **With Phase 7 (prefix caching and batching):** KVC adds nothing to Phase 7's scope or gate. Where both exist, KVC-4
  qualifies the combination:
  - **Prefix caching:** a cached block is keyed by its format, so a D16 block never serves a G or H request, or the
    reverse. Within a format, a hit equals cold compute bit for bit under Phase 7's 512-aligned rule. Per-position
    scales keep a cached block independent of later appends.
  - **Batching:** each session's tokens equal its solo run in the same format and configuration (Phase 7's bit rule).
    Admission against the KV ceiling and the cost model's cached-context term use the format's bytes per position.
- **Evidence at entry (2026-12-23):** the ANE-3G, ANE-3H and ANE-3I synthetic studies (the maintainer's ANE research,
  outside this repository) are background. They studied a compressed continuation after an FP16 prompt. G reduced
  sensitivity to fixed-scale saturation. H reduced pooled error on the tested outlier fixtures, with mixed
  maximum-error results. They establish neither whole-context quality nor EI speed: whole-prompt compression can change
  the first generated token and every later layer. Earlier throughput projections are planning scenarios only.
- **Decision:** the start of implementation and the choice of a shipping format stay open for the maintainer. KVC-4
  decides G and H separately.
- **Size (relative):** L (proposed, 2026-12-23). Most of the work is correctness across the cache lifecycle (KVC-2) and
  efficient attention over compressed KV, across three repositories (EI, DynamisMLKernels, DynamisGPU).
## Related decisions

KVR selects historical blocks and controls refresh. KVC defines the representation of the blocks. A combined comparison requires qualified formats and separate dense, full-refresh and stride controls. The Phase 7 scheduler can attach compatible immutable blocks within a sharing domain. An owner-specific G/H policy needs a versioned precision map and matched quality tests against uniform G and H.

[Retrieval and persistent memory](kv-retrieval.md) · [Shared reads and speculative verification](shared-reads.md) · [Roadmap](../roadmap.md)
