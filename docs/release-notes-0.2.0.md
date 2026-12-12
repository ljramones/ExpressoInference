# ExpressoInference 0.2.0

Phase 2a: the engine on DynamisMLKernels 0.2.0 (contract v2) and DynamisGPU 2.1.0. Outputs no longer depend on how many tokens share a pass (up to 16) or on what else runs; fast exact mode gives the same bits on every device; generation samples on the device. Requires DynamisMLKernels 0.2.0, DynamisGPU 2.1.0 and Vectrix 5.0.0.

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
- **Generation samples on the device (Phase 2a W5; DynamisMLKernels' C2.7 sampler).**
  - **How it draws:** `Session.generate` draws each token on the GPU by Gumbel-max keyed on (seed, absolute position, token id), and reads back only the token.
  - **Sampled outputs change; greedy outputs don't:** greedy is still the first largest logit.
  - **Repeatable:** the same prompt, temperature and seed give the same tokens.
  - **Non-finite logits:** they no longer throw during generation. NaN counts as −∞, as the sampler defines.
  - **`LlamaModel.Sampler` is deprecated:** it still samples host-side from returned logits with `Math.exp`, but `generate` no longer uses it and it doesn't reproduce `generate`'s tokens. DynamisMLKernels' `Sampler.reference` is the C2.7 twin for sampling returned logits.
  - **Logits:** `prefill`, `decode` and `append` still return full logits; they're read back only there.
- **Contract v2 attention by default (W5):** C2.4 decode attention for passes of at most 16 rows, and C2.5 prefill attention above 48 rows.
  - `-Dexpresso.attention=f16` / `-Dexpresso.prefill=f16` select the 0.1.x AttentionF16.
  - `LlamaModel.attentionKernels()` reports which kernels run.
- **Every pass of at most 16 rows runs C2.1 SKINNY (C2.2, W5).** Before, wide Q6_K weights (`ffn_down`) ran TILED from 14 rows on the M4 Max profile. As a result, an append of 1–16 tokens now gives every token the logits, and the following decode the bits, that decoding them one at a time gives.
- **New: `Session.append(input, AppendForm, outputOffsets…)`.**
  - `AppendForm.DECODE` computes appends of more than 16 tokens as 16-row decode passes, so every token equals decoding it alone.
  - `PREFILL`, the default, keeps prompt processing's passes of up to 512 rows.
- **New: fast exact mode (contract v2 C2.8, W5).**
  - **How to open it:** `LlamaModel.open(path, capacity, NumericMode.FAST_EXACT)`, or `-Dexpresso.numeric=fast-exact` as the default of the other opens.
  - **What it guarantees:** the same bits on every device. Decode runs C2.1 SKINNY, C2.4 attention, and fixed-order norms and epilogues. Prompts run the packed precision with the fixed-order portable flash.
  - **Cost:** decode stays within 15% of default mode (D8); prompt processing is slower, and the cost is published.
  - **New accessors:** `numericMode()` and `attentionKernels()`.
- **The RoPE table is computed with `StrictMath`,** so it's the same on every JVM and platform.
