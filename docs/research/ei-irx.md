# EI-IRX: exactness hazards in verification, sharing and residency

**Status (2026-12-29).** The four investigations and the Phase 7 revisit are proposed. After independent review, the maintainer adopted the [Phase 4 gate decisions](#phase-4-gate-decisions) below, prospectively. No experiment is authorized, and nothing in this plan has been run or measured on EI. Each experiment needs its own authorization; adopting a result is a separate decision, recorded in the [roadmap](../roadmap.md). The sources reach EI as hazards and test designs, never as throughput expectations: no EI speedup is projected here.

Placement: [Phase 4](../roadmap.md#phase-4-speculative-i-prompt-lookup-drafter) holds EI-IRX-1, EI-IRX-2 and EI-IRX-3 and the gate decisions; [Phase 7](../roadmap.md#phase-7-batched-decode-across-sessions) holds the cross-request revisit; [Phase 10](../roadmap.md#phase-10-moe-qwen3-30b-a3b-then-mixtral) holds EI-IRX-4, conditionally. The track is listed in [Order and dependencies](../roadmap.md#order-and-dependencies). The SPA-1 results and the matched R4/R5 comparison live in [shared reads](shared-reads.md#spa-1-five-row-skinny).

## Sources

| Source | Identity | Used for |
|---|---|---|
| *EI engineering handoff: determinism and performance lessons from Inferrax, llama.blood and SPA-1* (IRX-1R Addendum 1 §5 consolidated with Addendum 2), 2026-12-28 | SHA-256 `538774b73c882363bcbbe780999505688aa41968516d7c745da714fe05c9aa91` | Invariants I1–I7 (§1), exactness gates (§2), decision matrix (§3), EI-IRX-1–4 (§4), sharing rules (§6), sequence (§7), unavailable evidence (§9) |
| IRX-1R-A1 review package (F1 and F2 corrections), 2026-12-28; it carries the handoff byte for byte | SHA-256 `c004041969d50f010ec292d31d6e178a9181dd0361f4e53d1439d1f8f3f03e5b`. Members: R7-RECONCILIATION `1a8d43c70a28c0f91ad88943f8fc13c6dc7278da0279b09bd267217231deb73b`, F2-RESIDENCY `87c7cf6201eeb319d42044a5cc6ef61fa1c91b4445e4893d61538664a2dc1269`, CORRECTIONS-A1 `141a7e75a4217a1f95ab3ab718c25753b85192e5211fb0b9925f8e14a28f4c39`, LIMITATIONS `1a1b455dbe61a20fedb538206a6a96cb7be9d90149accd328876d7ba1909ec35` | The corrected R7 and residency findings. Where they differ from earlier IRX-1R prose, the corrections stand. |
| Inferrax at `122c14f`: Qwen4-35B-A3B 4-bit MoE with sparse QSA attention, M4 Max | through the package above | An external system: not EI, and not M5 evidence |
| *ExpressoInference SPA-0 · Shared-prefix attention*, source and historical review, snapshot of 2026-12-25 | package SHA-256 `d44d93204b2725ef4fcb6158361dd102dd64902c778c527d9a2a18c673653d1e`; 00-Assessment `9c9fd9112afe28ca92b7608e82fa88901acdf64e354e6137de116986ef08acbe` | llama.blood feasibility (§0.5), the Phase 4 byte budget, the Phase 7 baselines (§0.6–0.7) |
| llama.blood at `92072289abdaaf8221d9762dd5dd06fc6871562f`, as assessed by SPA-0 | pinned source | Shared prefix reads on Llama 3.2 1B and 3B, in its own setting |
| *SPA-1 · Five-row SKINNY verification*, 2026-12-26 | package SHA-256 `def96fdb1988d6944075ca4e2dbea0a628b1d7af8b7fe74caaed3f3f27011653`; 00-Assessment `b40f9aa41d87d4ec3bd9a572cb5d61a528bf17a3016531be9418f0699f7c03a3`; 01-Methods `3afcd51f0f0b2ddc2cbd7eab5a7b93d067259589d358a5f9f742d4bb93757157` | EI's R1/R4/R5/R8 on Llama 3.1 8B Instruct Q4_K_M, M4 Max |
| *Phase 4 registration, consolidated*, 2026-12-15, registered before any Phase 4 data, with its amendments of the same day | SHA-256 `d6980957f3941e6d14fe2ef68be5f76ed5056f0148ee141de760bd7409b2bad6` | Registered gates A1–A6, the drafter configuration, the adaptive-drafting design requirement and the open points §G; compared with the gate in [Phase 4 gate decisions](#phase-4-gate-decisions) |

Evidence labels follow the handoff: **D** demonstrated, in the named system only; **S** supported within a limited scope; **H** hypothesis; **R** rejected for EI's exact modes; **U** unavailable or unqualified.

## Findings carried forward, as corrected

**Arm names.** Inferrax labels its arms A1, A2, A2s and A3. Those labels are unrelated to the Phase 4 registration's A1–A6, so this plan uses descriptive names: *ordinary decode* (Inferrax A1), *unrejected verification* (A2), *span-matched control* (A2s; the package's frozen "shape-matched" rule) and *forced rejection with repair* (A3).

**Inferrax** (external; D unless marked). None of these predicts EI throughput.
- **Verification (R7).** Forced rejection with repair matched unrejected verification at 89/89 post-window observations over 17 checkpoints. Unrejected verification matched ordinary single-token decode at 0/89. The 222 post records cover 37 unique prompt positions, and the post-verification winner changed at 4 of them (code 28 and 108, chat 60 and 78), with forced rejection with repair equal to unrejected verification at each. No additional rollback damage was observed at the tested boundaries. The frozen span-matched rule was inconclusive ("not separable": the span-matched control differed from forced rejection with repair at 44/44). There are no direct hidden-state digests; hidden state was inferred from 3–14 downstream steps. *R7-RECONCILIATION; CORRECTIONS-A1 C-F1-2, C-F1-4, C-F1-5.*
- **4K order.** Emission order alone changed logits, and sorted emission was stable in 6/6 runs. The frozen 4K strengthening clause is unmet as written, so order is supported as the cause but not proven universal. One diagnostic run (RI) overflowed its top-k slot capture; it had no duplicate or out-of-range IDs. *LIMITATIONS L10; the package's disclosed limits.*
- **32K ties (S).** A lowest-ID tie rule made prefills equal in one process only. Cross-process repeatability is untested, and that diagnostic build (RST) changes the logits: it is not a fix. *LIMITATIONS L9.*
- **Fences.** Added barriers and a volatile copy did not stabilize 4K. Order has to come from construction, not from synchronization.
- **Residency.** A 6 GiB expert cap changes logits from prompt position 0, and the capped path repeats at a matched cache state. Logging of the cold capped request omitted prompt rows 0–7 in every layer, so its first difference is not established. Only the fully logged second capped request established the first difference: layer-1 router outputs (gating activations, not parameters) at row 0; routing IDs first differ at layer 2, row 17. Layer-0 routing is equal on every keyed row. Payloads matched by length and a 64-bit non-cryptographic hash (62,524 records), not by byte comparison. The mechanism remains open: there is no forced-route replay and no layer-0 output digest. All residency results are post hoc. *F2-RESIDENCY; CORRECTIONS-A1 C-F2-1 to C-F2-9; LIMITATIONS L6–L8.*
- **MLX** (mlx_vlm 0.8.3, an observation). Sparse decode equalled its reference at 16/16 steps at 4K and 32K. The median transient bytes per decode step grew from 115.6 to 823.8 MB (7.13×) between 4K and 32K. Attributing that growth to a full contiguous K/V copy per step is a hypothesis (H), and the timings were advisory. *LIMITATIONS L11.*

**llama.blood** (through SPA-0). Its multi-agent decoding reads a shared prefix once per eight-agent tile on Llama 3.2 1B and 3B, so sixteen agents still issue two sets of full-tile prefix loads. Its parity checks use a tolerance (maximum absolute error ≤ 1e-3) and token checks; none compares logit bits. For EI (SPA-0 §0.5), sharing an immutable historical tile among causally eligible verification rows is compatible in principle in both modes **only if each row executes its own C2.4 arithmetic unchanged**, in causal order. A five-row shared-read implementation is unqualified. Rejected for EI's exact modes (R): Blood's prefix/tail split-and-merge, which changes the reduction tree, and a direct transplant of its matrix-unit projections. Earlier EI shared-GQA mappings at 33,024 keys lost about 5.51 and 2.46 ms per token. Those are historical probes, not a prediction for a new design.

**SPA-1** (EI). R5 and R8 kept every bit at 4K and 32K in DEFAULT and FAST_EXACT. That is a correctness result; it carries no speed claim. R1 left a row unwritten, and it is kept as a negative control. No qualified R4/R5 timing pair exists. Details and the follow-up comparison: [shared reads](shared-reads.md#spa-1-five-row-skinny).

**Available only through the handoff.** The 7.98× full-copy estimate behind the MLX hypothesis: its derivation is not in the corrected package. Every other figure above traces to the corrected package documents or its original evidence records, or to the SPA-0 or SPA-1 packages. Some package claims can be re-derived only from local raw records the package does not carry: the 32K session digests, row-level residency keys beyond layer 2, the payload counts and the direct R7 vector checks (LIMITATIONS L1–L3).

**Unavailable.** SPA-0: historical command logs, independent 16-way logit parity, GPU counters, live traffic mix and five-row device measurements. SPA-1: register counts, spill bytes, occupancy, DRAM traffic, qualified timing, the 1,000-prompt gate, an adaptive policy and R8 performance. Inferrax: cross-process RST, hidden-state digests at R7 checkpoints, payload bytes, the cold request's rows 0–7, and M5 behavior. EI: no measurement of any kind was taken for this plan, and no Phase 4 start or gate is recorded.

## Exactness rules

These apply to every investigation below and to any EI path that claims an exact mode. Rules 1, 2 and 5 are the Phase 4 Bits gate as strengthened on 2026-12-29.

1. **The reference (I1).** Ordinary deterministic single-token execution with speculation off is the exactness reference for each numeric mode, at the same model, fixture, prefix, absolute position and mode: greedy decode for greedy qualification, and ordinary sampled decoding under identical seeds, draw streams, sampling settings and prefixes for sampled qualification. No other path (verification, batching, streaming, sharing or residency) serves as its own oracle. The reference build is released 0.3.0 with its pinned released dependencies, and it must first reproduce the four frozen contract-v2 captures (4K and 32K, default and fast exact) byte for byte.
2. **What must match.** Greedy: every finite FP32 logit of the full vector, also where the winner is unchanged; the emitted IDs; and the logically committed KV contents and positions, compared in a canonical logical order. Unused capacity, uncommitted scratch and physical addresses are excluded. A non-finite value fails. Sampled: identical draws and sampled outputs, matching committed state, and equal per-step logits at the same prefix; greedy and sampled controls stay distinct. Test rollback, truncation, reuse and the decoding that follows, including a later request after a rejection. Report the first differing position and element. State that cannot be read is reported as unverified, never assumed equal, and an unverified comparison doesn't pass.
3. **An independent checker.** The checker derives expected values from the pinned schedule and reference, never from the records under test, and is mutation-tested: planted mismatches, swapped labels, missing rows claimed complete and nulled baselines must all fail. Inferrax's original R7 verifier passed 11 of 39 such mutations before it was replaced.
4. **Separate verdicts (I7):** reference equality first, then repeatability, then performance. Token equality never implies logit agreement, and repeatability never implies agreement with the reference. No speed benefit waives a correctness gate.
5. **Coverage and repeatability.** Acceptance covers widths 1–16, DEFAULT and FAST_EXACT each against its own reference, every rejection boundary, the 4K/32K fixtures and the registered 1,000-prompt corpus. Case membership and denominators are fixed before execution. A missing comparison cannot pass, and a diagnostic subset cannot close a gate. The repeatability matrix covers:
   - fresh process against fresh process, and fresh against reused session;
   - chunked against unchunked prefill, at EI's 512-row prefill groups and around 8,192 where applicable;
   - changed width schedules;
   - exact ties and near-ties (top-1 margin below 0.01);
   - positions either side of the 32-key chunk, 64-token page and NSG class boundaries.

   Preserve row arithmetic, dequantization, reduction order and causal masks. Fill unwritten rows with sentinels and check them. Count repeated observations separately from unique positions.
6. **Performance evidence.** Matched 4K and 32K timing, reported separately at each context, under [host admission](#host-admission) and the shared-host protocol: measurement protocol v2 ([README, Measurement conditions](../../README.md)) under the shared benchmark lock, with A/B arms interleaved in one window and the canary rule of the [benchmark harness](../../bench/README.md) (5%). A vetoed or invalid timing window (display on, idle gate failed, canary out of tolerance) yields insufficient evidence, never a result.

## Outcomes

| Outcome | Evidence required |
|---|---|
| ADVANCE | Every required correctness cell passes bitwise, and repeatability passes. A performance claim also needs qualified matched 4K and 32K timing that meets the cited threshold. For an audit: a measured avoidable item with its owner and cost. ADVANCE supports a proposal to the maintainer, not adoption. |
| HOLD | Valid partial evidence, such as bits passing with timing not yet authorized, or a missing prerequisite phase, fixture, provenance or decision. |
| REJECT | A reproducible correctness failure in an exact mode, which blocks exact-mode adoption whatever the speed; a registered threshold missed on valid evidence; or a supported negative finding, which closes an audit. |
| INCONCLUSIVE | An invalid or underpowered run: a vetoed or noisy timing window, a failed noise control, incomplete coverage, a checker that fails its mutation tests, or fewer valid blocks than registered. An inconclusive or missing audit stays open. |

Authorizing an experiment is separate from adopting its result into the roadmap.

## Invariants

| # | Invariant | EI test | Where it applies |
|---|---|---|---|
| I1 | Ordinary deterministic single-token execution with speculation off is the exactness reference for each mode | Every exact-mode feature compared with it at the same model, fixture, prefix, position and mode | Exactness rule 1; the Phase 4 Bits gate; every investigation |
| I2 | Bitwise correctness before performance qualification | Gate order: bits, repeatability, timing | Phase 4 gate decisions; SPA-1 follow-up |
| I3 | Stable selection order and deterministic tie-breaking | Adversarial ties and near-ties; shuffled emission order in a test build; repeated processes | EI-IRX-1, EI-IRX-3 (drafter candidates, sampler), EI-IRX-4 (router) |
| I4 | Arithmetic order preserved when memory reads are shared | Shared-read kernel against the single-row kernel, bitwise per row at every width | SPA-1 follow-up, SPA-2, the Phase 7 revisit |
| I5 | Batch-invariant verification in exact modes | The EI-IRX-3 arm test at widths 1–16 | EI-IRX-3, the Phase 7 revisit |
| I6 | Results independent of cache residency | Resident, cold-capped and warm-capped paths, bitwise, with complete keyed routing | EI-IRX-4 |
| I7 | Correctness, repeatability and performance qualified separately | Three verdicts per feature | Exactness rule 4; every investigation |

## Phase 4 gate decisions

Adopted by the maintainer on 2026-12-29, after independent review of this plan. They are prospective: they apply to qualification runs not yet made, and no earlier result is reclassified. The roadmap's [Phase 4 exit gate](../roadmap.md#phase-4-speculative-i-prompt-lookup-drafter) carries the gate text. The registration itself is unchanged.

| Registered 2026-12-15 | Roadmap after 2026-12-29 | Kind |
|---|---|---|
| A1 Bits: greedy and sampled output byte-identical to plain decode on the 4K/32K fixtures and a 1,000-prompt corpus | Kept and strengthened: exactness rules 1, 2 and 5 above | Adopted requirement; untested; the corpus is not yet built |
| A2 Verify cost: ≤ 1.1× a decode step for k ≤ 4 at 4K and 32K, curve to k = 15 published | Unchanged. Turning speculation off at 32K doesn't waive it. Millisecond budgets from historical rates are illustrative only | Adopted requirement; untested |
| A3 Prefill unchanged (±1%, 32K protocol); drafting reads no weights | Unchanged | Adopted requirement; untested |
| A4 Speedup ≥ 1.6× on the input-grounded corpus, ≥ 0.98× on the no-match corpus | Unchanged. No-match stays separate from immediate rejection | Adopted requirement; untested |
| A5 Throughput ≥ 0.98× speculation-off on the immediate-rejection workload, adaptive drafting on, at 4K and 32K | Restored to the gate, at each of 4K and 32K. The run shows actual attempts, rejections, width adaptation and disabling decisions, so a permanently disabled drafter cannot pass vacuously | Adopted requirement; untested; open until the adaptive policy exists |
| A6 Any amendment keeps the downside test and is approved by the maintainer before the qualification; a long-context fallback is proposed as an amendment before the run | Restored to the gate. Each amendment records its version, reason, approver, date and affected runs. Prior results are never reclassified retroactively. A fallback that changes acceptance needs its own A6 decision | Adopted requirement |
| Amendment 1 (12:05): drafter `Speculation(7, 3, 3)`; adaptive drafting starts at k = 1, widens only on acceptance, collapses on the first rejection | Kept. The adaptive policy and an explicit off switch are a pending deliverable before A5; fixed-width verification is qualified first | Unimplemented capability |
| B1–B12 recorded measurements; workloads and corpora pinned before any timing; the order rules (§D) | Kept as registered, not gated | Unexecuted tests |
| — | EI-IRX-3 is the first future diagnostic; released 0.3.0 is the reference; the port is a candidate only after its provenance is established | Planned; not authorized |
| — | EI-IRX-2 and EI-IRX-1 need reviewed dispositions before Phase 4 performance sign-off | Adopted requirement; audits not run |

### Materiality

For EI-IRX-1 and EI-IRX-2:
- **Measured from:** matched baseline variability (the same build and arm repeated), observer overhead (tracing on against off), avoidable critical-path time, bytes per step, and the effect on the existing performance budget (the verify-cost gate and the qualified decode rates).
- **Frozen before any candidate comparison:** the minimum meaningful effect, the noise rule, the exclusion criteria, the repetitions and the decision thresholds.
- **Reported separately** at 4K and 32K.
- **Not used:** numeric cutoffs derived from Inferrax's ratios. Logical bytes are an expected floor and are never presented as measured physical traffic.
- **Disposition:** a supported negative finding, or an owned and costed finding with an explicit decision, reviewed before Phase 4 performance sign-off. Neither audit by itself requires an optimization or blocks correctness work.

### Host admission

- [DynamisBench](https://github.com/ljramones/DynamisBench) owns the proposed shared-host admission and measurement infrastructure. EI demonstrates its readiness before any scoring.
- Required: verified display sleep, idle checks, thermal and power controls, shared exclusion through the shared benchmark lock, and restoration, under the approved protocol.
- A vetoed run supplies no timing evidence. Even an unscored hardware diagnostic follows host admission.
- These decisions grant no diagnostic or timing authority.

## EI-IRX-1: Memory traffic and materialization audit

**High priority. Proposed; scheduled after EI-IRX-3's first correctness probe, with EI-IRX-2. A reviewed disposition is required before Phase 4 performance sign-off (decided 2026-12-29).** Hypothesis (H): some bytes moved per step are materializations the arithmetic does not need, such as contiguous copies of views, dequantized temporaries, gathered K/V or duplicated tile loads. At 32K they could weigh on decode and verification. Evidence: MLX's 7.13× transient growth (an observation, attribution H); EI's 8-row C2.4 attention costs 4.15× one row at 32K ([research log](../research-log.md), 2026-12-10).

| Field | Plan |
|---|---|
| Owner (role) | EI integration: inventory and attribution. DynamisMLKernels: kernel-internal buffers. DynamisGPU: allocation and transfer accounting. The maintainer decides. |
| Prerequisites | The reference build reproducing the four frozen captures; EI-IRX-3's first probe; a trace method chosen; the materiality rules frozen |
| Baseline | Released 0.3.0 single-row decode. For verification, the groundwork port at `b2afabd`, only once its provenance is established. Expected logical bytes from SPA-0's Phase 4 byte budget, as a floor. |
| First experiment (separately authorized) | Inventory allocations, copies and temporary K/V materialization for a matched 4K and 32K decode step and a k = 4 verification pass: every buffer allocated, written or copied, its size, and whether it scales with context. Read-only, with no kernel change and no timing claim. |
| Expanded matrix | Depths 1K, 4K, 8K, 16K and 32K, to separate fixed from context-scaled buffers; k = 1, 4, 8 and 15; both modes; per-kernel bytes read and written from counters or a GPU capture where available, otherwise analytic |
| Controls | Allocation size reported separately from bytes actually transferred; Phase 2b's zero-allocation counter test; the logical byte budget as the expected floor; unchanged bits before and after any later change |
| Metrics | Bytes per step by buffer class, separately at 4K and 32K, with the growth ratio; allocations and copies per step; transferred bytes where measurable |
| Failure cases | Attributing time to bytes without a controlled comparison (the MLX case); counting allocation size or logical bytes as measured traffic; a de-materialization that changes tile order or partitioning (I3, I4) |
| Stop conditions | Classes not separable by counters or analysis: INCONCLUSIVE, and the audit stays open. No context-scaled materialization beyond the arithmetic's own reads: REJECT, closing the audit as a supported negative. |
| Fallback | Analytic accounting from shapes, the page table and the dispatch list |
| Review evidence | The inventory and its method and limits; an owner and a cost for each avoidable item, or the negative finding |
| Thresholds | None registered for avoidable traffic. **To freeze before any candidate comparison:** the buffer classes, the definition of avoidable (not required by the arithmetic) and the [materiality](#materiality) rules. Any later change inherits the frozen captures and the Phase 4 verify-cost gate. |
| Decision | A reviewed disposition before Phase 4 performance sign-off: measured avoidable traffic with its owner, its cost and an explicit decision, or a supported negative finding |

## EI-IRX-2: Submission and synchronization audit

**High priority. Proposed; scheduled after EI-IRX-3's first correctness probe, with EI-IRX-1. A reviewed disposition is required before Phase 4 performance sign-off (decided 2026-12-29).** Hypothesis (H): fixed costs per step are a material share of verification cost at small k. These include command buffers, encoders, host waits, readbacks and Java–native transitions. Synchronization does not by itself provide determinism: Inferrax's added barriers did not stabilize its 4K order. EI's evidence includes several items. Concurrent encoding with barriers was slower than serial encoding for single-token decode. Returning the full logits row costs under 1% of decode ([research log](../research-log.md), 2026-12-14 and 2026-12-12). The historical host gap near 1.2 ms per token predates pipelining and cannot be added to pipelined times ([engine evidence](engine-evidence.md)).

| Field | Plan |
|---|---|
| Owner (role) | EI integration: the decode and verification loop. DynamisGPU: command, ordering and completion primitives. The maintainer decides. |
| Prerequisites | As EI-IRX-1; tracing that does not change bits (the Phase 3 observability rule) |
| Baseline | 0.3.0 pipelined decode (the host prepares step n+1 while the GPU runs step n); the groundwork port's verification pass, once its provenance is established |
| First experiment (separately authorized) | Count submissions, waits, readbacks and synchronization points in a 4K decode step, then contrast 32K. Reconcile the wall, host and GPU timelines. Then repeat for one k = 4 verification pass. No timing claim. |
| Expanded matrix | k = 1, 4, 8 and 15 at 4K and 32K; pipelining on and off; accept, reject and drain-before-page-growth paths |
| Controls | The same trace twice; an empty-kernel dispatch floor; equal counts with tracing on and off (tracing perturbs timing, so counts decide and timestamps are advisory) |
| Metrics | Submissions, waits and readbacks per token; for each wait, whether the GPU idles behind it; GPU-busy against wall time under the qualified protocol; reported separately at 4K and 32K |
| Failure cases | Relying on a fence to fix order; merging submissions in a way that reorders dependent writes; treating one wait per token as a target |
| Stop conditions | Counts that differ between identical traces: INCONCLUSIVE, and the audit stays open. No avoidable wait on the critical path: REJECT, closing the audit as a supported negative. |
| Fallback | Instrumented counts from the engine's own step records |
| Review evidence | The timeline for each step; for each proposed consolidation, evidence that the wait is avoidable and on the critical path, plus its bit check |
| Thresholds | Phase 3's observability rules (no bit changes; overhead under 0.5% of a 4K step) for any shipped instrumentation; Phase 4's verify cost of at most 1.1× a decode step. **To freeze before any candidate comparison:** the step boundary, the definition of the critical path, the trace tool and the [materiality](#materiality) rules. |
| Decision | A reviewed disposition before Phase 4 performance sign-off. Establish whether a wait is avoidable and on the critical path before proposing consolidation. One wait per token is an observation, never a target. |

## EI-IRX-3: Batch-invariant speculative verification

**High priority, a Phase 4 correctness prerequisite. Planned as the first future diagnostic (decided 2026-12-29); not authorized to run.** Hypothesis: a verification pass of k + 1 ≤ 16 rows gives each row FP32 results bit-identical to single-row decode if each row runs the same arithmetic sequence (reduction order, partitioning, dequantization, kernel specialization) and only memory reads are shared. Inferrax shows why the reference must be ordinary decode: forced rejection with repair matched unrejected verification, and no additional rollback damage was observed at the tested boundaries, yet unrejected verification never matched single-token decode. A comparison of the verifier with itself would have hidden that. Phase 2a already gates batch invariance for 1–16 packed rows. SPA-1 passed integrated parity at k = 4 for R4, R5 and R8, a correctness result with no speed claim.

| Field | Plan |
|---|---|
| Owner (role) | EI integration: the verification boundary, rollback and checker. DynamisMLKernels: kernel arithmetic and CPU-oracle parity. An independent reviewer checks the checker. The maintainer decides. |
| Prerequisites | Phase 2b. The reference pinned: released 0.3.0 with its pinned released dependencies, reproducing the four frozen captures. The candidate (the groundwork port or its successor) identified by its exact source, artifact and dependency provenance, including the DynamisMLKernels SNAPSHOT discrepancy ([shared reads](shared-reads.md#spa-1-five-row-skinny)). An ordinary speculation-off control on that same candidate stack that matches the released baseline before any difference is attributed. A mutation-tested checker. If provenance stays unresolved, integrated verification is blocked. |
| Baseline | Ordinary decode: single-token execution with speculation off at the same checkpoint, prefix, position and mode |
| First experiment (separately authorized) | k = 4, DEFAULT, at one preselected 4K and one preselected 32K checkpoint. Arms, all at a matching prefix and position: ordinary decode; ordinary repeat (the baseline-nondeterminism control); unrejected verification; span-matched control; forced rejection with repair (the last draft rejected, then repaired). Record the measured acceptance events. Compare full FP32 logits for every window row and 3–16 post-window steps, committed KV contents and positions, and token IDs. SPA-1's R1 unwritten-row case runs as a required negative control. |
| Expanded matrix | Widths 1–16 (k + 1 ≤ 16); DEFAULT and FAST_EXACT, each against its own reference; rejection at every draft index, stops inside accepted drafts and full acceptance; positions either side of 32-key chunk, 64-token page and NSG boundaries; truncation, page re-admission and a later request after a rejection; greedy and sampled draws under identical seeds and draw streams; pipelining on and off; changed width schedules; overlapping checkpoints; then the 4K/32K fixtures and the 1,000-prompt corpus |
| Controls | SPA-1's R1 unwritten-row defect as a required, width-specific negative control, which the checker must detect; a deliberately mutated row the checker must reject; unwritten-row sentinels; ordinary decode against its repeat |
| Metrics | Bit differences per row (count, first position and element); committed-KV equality in canonical logical order; token equality; unverified state listed. Only after the bits pass: Tverify/Tplain for k = 1 to 15 under host admission. |
| Failure cases | Row-count-specific kernel paths (R1); matrix-unit accumulation in DEFAULT (unqualified); split-and-merge; KV written by verification that differs from single-row KV |
| Stop conditions | Any reproducible bit difference in an exact mode stops that arm: REJECT for exact-mode adoption. Ordinary decode differing from its repeat: INCONCLUSIVE, with baseline nondeterminism investigated first. Unresolved candidate provenance: HOLD, with integrated verification blocked. |
| Fallback | Ordinary decode with speculation off. It preserves behavior but does not pass the Phase 4 gate. A release-only projection probe cannot qualify the port. |
| Review evidence | Per-arm logit and KV digests with the first-difference report; the acceptance events; the checker's mutation results; the provenance record; unverified state listed |
| Thresholds | The Phase 4 Bits gate as strengthened on 2026-12-29 (exactness rules 1, 2 and 5); the Phase 2a and 2b batch-invariance gates. **To freeze before execution:** the checkpoints, fixtures, digest method, case membership and denominators, the 1,000-prompt corpus, and the drafter configuration and adaptive policy (registration §G). |
| Decision | Exact agreement with the reference before speed qualification; all supported widths, modes and rejection boundaries before acceptance. The first probe is diagnostic and cannot close the gate. |

## EI-IRX-4: Deterministic expert streaming and residency

**Conditional, for a future MoE phase, expected to be Phase 10. Proposed.** It applies only if EI introduces capped, cold, warm or streamed expert residency. Phase 10's scope excludes an SSD tier unless weights exceed memory, and both of its targets fit in memory. **It never blocks dense-model work.** Hypothesis: MoE output is independent of residency only if the expert path runs the same arithmetic whatever the source of the bytes and however loads are batched.

| Field | Plan |
|---|---|
| Owner (role) | EI integration: routing, residency policy and receipts. DynamisMLKernels: router and expert kernels. DynamisGPU: buffers and transfers. The maintainer decides. |
| Prerequisites | Phase 10's router with deterministic tie-breaking; a residency mechanism actually in scope |
| Baseline | The fully resident path, which is kept as the reference and the fallback |
| First experiment (separately authorized) | On the first suitable MoE model: one prompt and 32 positions, resident against one cold-capped and one warm-capped configuration. Routing logs are keyed by request, token, layer and row, and coverage is validated as complete before any comparison. Add a layer-0 output digest. |
| Expanded matrix | Cross-process runs at a matched cache state; 4K and 32K; forced-route replay to separate routing from kernel effects; direct byte comparison of loaded payloads; adversarial router ties |
| Controls | Complete keyed coverage with no unnamed rows; resident against resident; forced routes |
| Metrics | Bitwise logits, routing IDs and gating scores across residency states; load counts, bytes streamed per token and residency hit rate; timing only if streaming is in scope |
| Failure cases | Incomplete logging (Inferrax's cold rows 0–7); hash-only payload checks; miss-path kernels or batching that differ from the resident path |
| Stop conditions | Incomplete coverage: INCONCLUSIVE. Any bit difference: REJECT residency for exact modes. |
| Fallback | The fully resident path |
| Review evidence | Coverage reports, keyed first-difference reports, payload byte comparisons and replay results |
| Thresholds | Phase 10's exit gate (routing and outputs bit-identical solo and batched) and its deterministic tie-breaking. **To freeze at Phase 10's start:** the model, the cap sizes, the residency mechanism and the key schema. |
| Decision | Complete coverage, deterministic ties, matching routes and gating scores, and bit-identical results |

## Phase 7: cross-request exactness and shared reads

Phase 7 revisits these questions for independent requests. The existing Phase 7 exit gate is unchanged. SPA-3 in [shared reads](shared-reads.md#phase-7-serving) holds the matching design.
- **Batch invariance across requests:** reuse EI-IRX-3's arm design across sessions within the invariance width. Each session's logits, committed KV and tokens must equal its solo run in the same configuration.
- **Causal isolation:** no session sees another's candidates, private tails, pages or speculative state.
- **Sharing domain:** prefix reads are shared only inside one authorized sharing domain. Barista authorizes; EI checks eligibility and falls back to independent attention.
- **Three separate baselines:** (A) independent storage and reads; (B) shared immutable prefix storage with independent reads; (C) the storage and schedule of B with genuinely shared reads. A against B tests prefill, time to first token and residency; B against C tests reads. Controls: no common prefix, one live request, and incompatible domains.
- **Metrics:** per-request first-token and inter-token p50, p95 and p99, per-client and aggregate throughput, queue wait, occupancy and fairness, including cancellations and cache misses.
- **Why shared historical tiles may help:** eight requests on a 32,768-token common prefix with 64 private positions each ask for 32.06 GiB of K+V payload per step when read independently, against 4.06 GiB in one shared-read group. That is SPA-0's logical arithmetic, not a measured or projected gain: caches, scratch and queue delay can erase it.
- **Why split-and-merge stays unqualified:** normalizing a prefix and a tail separately and merging them reassociates C2.4's interleaved streams and changes the reduction tree, even at an aligned cut. Only a design that keeps each query's own C2.4 stream state, partitioning and causal order (I4) is a candidate ([research log](../research-log.md), 2026-12-13, on split-K).

## Traceability

| Item | Roadmap section | Future tests | Decision owner |
|---|---|---|---|
| Phase 4 gate decisions | [Phase 4](../roadmap.md#phase-4-speculative-i-prompt-lookup-drafter), status and exit gate (Bits, A5, A6) | Bits coverage at widths 1–16 in both modes; immediate rejection at 4K and 32K with adaptive drafting on; amendment records | Maintainer |
| EI-IRX-1 | Phase 4, EI-IRX work (audits before performance sign-off) | Allocation and copy inventory at 4K/32K after EI-IRX-3's first probe; depth sweep | Maintainer, on EI integration's evidence |
| EI-IRX-2 | Phase 4, EI-IRX work (audits before performance sign-off) | Submission, wait and readback counts at 4K, then 32K; timeline reconciliation | Maintainer, on EI integration's evidence |
| EI-IRX-3 | Phase 4, first future diagnostic; the Bits gate | The five arms at k = 4, DEFAULT, one 4K and one 32K checkpoint, with the R1 negative control; then widths 1–16 in both modes | Maintainer, after independent review of the checker |
| EI-IRX-4 | [Phase 10](../roadmap.md#phase-10-moe-qwen3-30b-a3b-then-mixtral), conditional | Resident against cold- and warm-capped, fully keyed | Maintainer, at Phase 10 |
| Phase 7 revisit | [Phase 7](../roadmap.md#phase-7-batched-decode-across-sessions), In | Cross-session arms; baselines A, B and C; per-request latency | Maintainer, with Barista for sharing domains |
| I1 | Phase 4 exit gate (Bits); this plan's exactness rule 1 | Ordinary decode with speculation off in every comparison | Maintainer |
| I2 | Phase 4 gate decisions; the SPA-1 follow-up | Bits before timing | Maintainer |
| I3 | Phase 4 (EI-IRX-1, EI-IRX-3); Phase 10 router | Ties, near-ties, shuffled emission | Maintainer, with DynamisMLKernels |
| I4 | Phase 4 multi-row attention risk (SPA-2); Phase 7 revisit | Shared-read against single-row, per row, per width | Maintainer, with DynamisMLKernels |
| I5 | Phase 4 (EI-IRX-3, Bits coverage); Phase 7 revisit | Arm test at widths 1–16 | Maintainer |
| I6 | Phase 10 (EI-IRX-4) | Residency arms | Maintainer, at Phase 10 |
| I7 | Phase 4 exit gate (separate verdicts); this plan's outcomes | Three verdicts per feature | Maintainer |
