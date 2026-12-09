# ExpressoInference 0.1.0

The first release of the standalone Java 25 inference engine for the Llama 3.1 8B Instruct Q4_K_M GGUF on native Apple M4 Max Metal. It is distributed as a GitHub Maven bundle, `expresso-inference-0.1.0-maven.zip`. Check it against the release's `SHA256SUMS`, then run `sh install.sh`.

## Coordinates and runtime

- `org.dynamisengine:expresso-inference:0.1.0`, JPMS automatic module `org.dynamisengine.expresso.inference`, package `org.dynamisengine.nn.inference.llama31metal`.
- **Runtime:** GitHub release bundles, each installed by its SHA-256:
  - Vectrix 5.0.0;
  - DynamisGPU 2.0.0;
  - DynamisMLKernels 0.1.1.
- **No dependency on NNJava.** The optional [NNJavaBridge](https://github.com/ljramones/NNJavaBridge) adapts NNJava-built models.

## What it does

**Model and sessions:**
- `LlamaModel.open(path, capacity)` validates the GGUF before it opens Metal. It keeps the 32 layers and the Q6_K vocabulary head resident.
- Sessions own a paged FP16 KV cache. Every model shares one pool of up to 131,072 tokens.
- Session operations: `prefill`, `decode`, `append` with selected output rows, `truncate`, `generate` (greedy or seeded temperature sampling with native end-of-generation stops), `Sampler`, `fork`, and staged private questions on a shared prefix.
- The checkpoint's own tokenizer, at byte parity with the pinned llama.cpp.

**Observability**, new in this release:
- `lastStep()` reports the most recent step's rows, wall time and GPU time, plus per-dispatch GPU times while `profileDispatches(true)` is on.
- `kvUsage()` reports pages in use and the high-water mark.
- `Session.lastGeneration()` reports time to first token and the gaps between tokens.

## Accuracy

Verified for this release in the published baseline campaign, whose gates section has the details:
- **Frozen capture:** outputs at 4K and 32K depth are byte-identical to the frozen capture.
- **Engine logits against llama.cpp:** they pass the llama.cpp gates (KL ≤ 0.01 nats, max abs ≤ 1, RMS ≤ 0.15, top-1 within top-5) against references from a llama.cpp built from pinned source (`1579b025`, b12977; `oracle/`).
- **Tokenizer:** parity with that build's tokenizer, across 2,660 encode and 5,320 decode comparisons.

## Performance

These numbers are from the published baseline, [`bench/results/2026-12-09-m4max`](../bench/results/2026-12-09-m4max/README.md). It was recorded on a 40-core M4 Max with 128 GiB, on AC power in High Power mode, by `bench/run.py` from SHA-256-pinned inputs.

| Depth | Decode (tok/s) | Prompt (tok/s) | llama.cpp decode | MLX decode |
|---:|---:|---:|---:|---:|
| 4,096 | 61.5 | 687.0 | 78.4 | 88.9 |
| 32,768 | 38.0 | 381.6 | 47.3 | 49.8 |

Our decode also returns a full FP32 logit row to the host on every step. At 32K, cooled runs vary between processes by about 3%, with occasional processes 3–7% slower; the baseline README describes this.

## Limits

- **One checkpoint:** the engine accepts only the Llama 3.1 8B Instruct Q4_K_M mapping. Other files are refused at open.
- **One GPU:** the adapter must be named "Apple M4 Max". Other Apple Silicon is refused until the general-model phase of the roadmap.
- **macOS 15 or later** is required, the first release where Metal's floating-point contraction can be switched off. M4 Max Macs ship with it. Later releases refuse to start on older macOS; there is no degraded mode.
- **KV capacity:** 131,072 KV tokens in total, across all sessions of a model.
- **Sampling:** sampling runs on the host, and each step copies the logits back to it.
- **Determinism:** outputs are deterministic on this device for a given call sequence. Batch invariance across packed row counts is not yet guaranteed.

## Building from source

See the README's Build and Releasing sections. The release build is reproducible: two builds from the release commit give identical assets.
