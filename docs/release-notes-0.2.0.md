# ExpressoInference 0.2.0 (draft)

Draft, filled in as Phase 2a lands: DynamisMLKernels 0.2.0 (contract v2) and its re-qualification. Not released.

## Behaviour changes to check

- **Default-mode output bits change.** Contract v2 changes summation orders (the C2.1 GEMV order, C2.4 decode attention and C2.5 prefill attention). Outputs are no longer byte-identical to the 0.1.x frozen capture; the new capture is frozen at Phase 2a's re-qualification (W7).
- **FP16 weight reconstruction is the default prefill precision** (Phase 2a decision D7, 2026-12-11).
  - `LlamaModel.open(path, capacity)` now selects `PrefillPrecision.FP16_RECONSTRUCTION`. In 0.1.x it selected `PACKED`.
  - Reconstruction covers prompt and append passes of 17–512 rows (decision D6); in 0.1.x it covered 512-row passes only.
  - It rounds differently from the packed route, so default-mode prompt, append and following-decode outputs change bits. Passes of 16 rows or fewer (decode, verify, short appends) are unaffected by the precision.
  - `PrefillPrecision.PACKED` keeps the fixed-order packed route, which fast exact mode uses for prompts. It is about 2.4× slower at prompt processing.
  - `PrefillPrecision.ALLOW_FP16_AT_512` is a deprecated alias of `FP16_RECONSTRUCTION`.
  - **Conditions of the switch:**
    - Reconstruction repeats bit for bit across processes on the same device. Verified 2026-12-11: fresh processes gave identical logits at 8K and 32K, for prompts and for appends of 17 to 511 rows.
    - The llama.cpp accuracy gates pass with reconstruction at 17–256-row appends over 8K and 32K (worst KL 1.06e-4).
