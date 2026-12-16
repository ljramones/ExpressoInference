# ExpressoInference

ExpressoInference is a standalone Java 25 inference engine. It runs the Llama 3.1 8B Instruct Q4_K_M GGUF mapping on native Apple M4 Max Metal. A model holds the 32 distinct layers and the Q6_K vocabulary head. A session owns an advancing paged FP16 KV cache. The public API returns complete FP32 logits, accepts application-supplied token IDs and offers the checkpoint's own tokenizer for text input.

The engine has no dependency on the NNJava framework, its training stack or NNJavaBridge. Applications that build or train models with NNJava can use the optional [NNJavaBridge](https://github.com/ljramones/NNJavaBridge) adapter. This repository was split out of NNJava; [docs/provenance.md](docs/provenance.md) records the source commit and history, and [docs/migration.md](docs/migration.md) lists the changes for callers of the former `nnjava-gguf-metal` module.

## Architecture

### Repositories

<img src="docs/images/inference-stack.png" width="640" alt="How the repositories relate: NNJavaBridge connects NNJava models to the ExpressoInference engine; ExpressoInference runs on DynamisMLKernels (quantized GEMV, decode attention, prefill attention, sampler), which uses Vectrix and runs on DynamisGPU; NNJava builds on Vectrix; DynamisGPU targets Metal (the M4 Max production path) and Vulkan (MoltenVK, lavapipe in CI)">

### Request flow

![How a request moves through ExpressoInference: CPU tokenizer and prefill chunking, a GPU forward pass of 1 to 512 rows through all 32 layers (RMSNorm, Q/K/V projections, RoPE, KV write and attention, O projection, RMSNorm, fused up/gate SwiGLU, down projection, then the final RMSNorm and LM head), the CPU sampler and stop check, with each generated token fed back as one decode row](docs/images/inference-engine.png)

## Roadmap and status

**Where we are (2026-12-16):** Phases 2a, 2b, 3 and 5x are done.
- **2a, the deterministic foundation:** same-device determinism; batch invariance proven in the engine on every row of passes of up to 16 tokens at 4K and 32K; a fast exact mode for identical results across devices.
- **2b, the serving foundation:** growable KV with admission and a typed refusal at the memory ceiling; logit masks and bias; a multi-row vocabulary head; seeds on fork; zero allocation per decode step.
- **3, decode speed (0.3.0):** pipelined decode (the host prepares step n+1 while the GPU runs step n), fast kernel routes for single-token decode, the stacked q|k|v projection, decode pipelines created at load, and an observability slice (metrics, JFR events, a reproducibility receipt per request). Every change is bit-identical to 2a's frozen captures in both modes. Phase 3 closed at its tier 2 at both depths.
- **5x, the shared tokenizer (0.4.0):** the tokenizer moved to the library [Burr](https://github.com/ljramones/Burr), shared with NNJava and later consumers. Token IDs and outputs are unchanged: the four frozen captures are byte-identical, and a differential fuzz against 0.3.0's tokenizer found no difference. The receipt records the Burr version and its definition identity.

Next: Phase 4, prompt-lookup speculation.

| | Decode 4K / 32K | Prompt 4K / 32K |
|---|---:|---:|
| 0.3.0 (default mode, M4 Max) | 81.56 / 46.23 tok/s | 710 / 438 tok/s |
| Next decode targets | 82 / 47.5 (tier 1); 84.61 / 48.66 (MLX-normalized parity) | Phase 7b (after Phase 7) |

*0.3.0: the matched three-engine qualification of 2026-12-15 (below): one request per fresh process, a raw 4K or 32K prompt, 128 greedy tokens, decode straight after the prefill with no warm-up, display off, medians of 15 runs per engine. Fast exact mode decodes at 75.32 / 46.39 tok/s; its prompt processing is slower (263 / 132 tok/s), see the [release notes](docs/release-notes-0.3.0.md).*

**Decode on a common basis.** % of floor = tok/s ÷ (498.7 GB/s ÷ bytes streamed per token: weights plus KV at the mean decode position).

| Engine | Model file (SHA-256) | Format | Bytes / token 4K / 32K | Decode tok/s 4K / 32K | % of floor 4K / 32K |
|---|---|---|---|---:|---:|
| ExpressoInference 0.3.0, default mode | Llama 3.1 8B Instruct `667b0c19…` | Q4_K_M | 5.16 / 8.92 GB | 81.56 / 46.23 | 84.4% / 82.7% |
| ExpressoInference 0.3.0, fast exact | Llama 3.1 8B Instruct `667b0c19…` | Q4_K_M | 5.16 / 8.92 GB | 75.32 / 46.39 | 78.0% / 83.0% |
| llama.cpp b12977 | Llama 3.1 8B Instruct `667b0c19…` | Q4_K_M | 5.16 / 8.92 GB | 81.20 / 42.71 | 84.1% / 76.4% |
| MLX 0.32.5 | mlx-community Llama 3.1 8B Instruct 4-bit `08eff50f…` | MLX 4-bit (g64) | 4.77 / 8.53 GB | 91.62 / 50.92 | 87.6% / 87.0% |

*All four in one qualification (2026-12-15), interleaved by a recorded seed in the same timing windows, each engine's own decode figure, medians of 15 valid runs of 15. MLX runs its own 4-bit format, which streams about 8.6% fewer bytes per token, so its raw tok/s isn't like for like with the Q4_K_M rows; % of floor is. **Against llama.cpp:** parity at 4K (ratio 1.004). At 32K the median ratio is 1.082, but it reflects fewer slow-state runs of ours in this sample (4 of 15 against llama.cpp's 8 of 15; not a significant difference); within each GPU state llama.cpp is faster (ours ÷ llama.cpp 0.991 fast, 0.965 slow), so this is parity at 32K, not a lead. **Against MLX:** 3.1 points below MLX's % of floor at 4K and 4.3 at 32K. **Time to first token:** llama.cpp's figure is its prompt-evaluation time; ours is the time to the first token through `generate()`, about 75 ms more at 4K than our prompt pass alone, so compare prompt rates (710 / 438 tok/s ours, 832 / 413 llama.cpp, 903 / 529 MLX).*

**Measurement conditions.** From 2026-12-13, every timing gate runs under the same conditions, including the MLX and llama.cpp runs:
- the M4 Max on AC power, in High Power mode, under a wake assertion;
- the display off;
- no CI jobs or builds running;
- arms compared A/B are interleaved in the same window, never run in separate sessions;
- background CPU, memory pressure and swap logged for every run;
- the machine itself set up for benchmarking (since 2026-12-13): automatic App Store updates off; lock screen and wallpaper a still image, with no Aerial and no screen saver.

- **measurement protocol v2 (from 2026-12-15 19:10):** Time Machine automatic backups off, and a CPU-idle check before every timed process (no process above 20% of a core over 5 s and a 1-minute load average of at most 3.0, re-sampled for up to 180 s; otherwise the campaign stops). The 0.3.0 qualification ran under v1, with Finder using about one core and a Docker VM at about 30% CPU on the machine; the load was the same for all four engines, which ran interleaved.

Why: in Phase 2b's overnight run, display-on runs were 2.3% slower at 32K, and background load moved single runs between GPU states, from 4% slower to 2% faster. Comparisons across sessions name the protocol version.

| Phase | What | Status | Date |
|---|---|---|---|
| 1 | Baseline and benchmarks | Done | 2026-12-09 |
| 2a | Deterministic kernels, contract v2, fast exact mode | Done | 2026-12-12 |
| 2b | Serving foundation (KV growth, masks, zero allocation) | Done | 2026-12-13 |
| 3 | Decode speed (closed at tier 2: 81.56 / 46.23 tok/s) | Done | 2026-12-15 |
| 5x | The shared tokenizer, Burr (released in 0.4.0) | Done | 2026-12-16 |
| 4 | Prompt-lookup speculation (with shared-read attention and a GPU-resident verify loop) | Planned | ~2026-12-21 |
| — | Load time (a parallel repack, then a repacked-weight cache; alongside Phase 4) | Planned | ~2026-12-19 |
| 5 | General Llama-family loading from GGUF | Planned | ~2026-12-23 |
| 5b | Engine API for Barista (5b-1, after Phase 4) and chat rendering (5b-2, with Phase 5) | Planned | Open |
| 6 | Qwen3 and Gemma 3 | Planned | ~2026-12-26 |
| 7 | Batching and serving | Planned | ~2026-12-30 |
| 7b | Prompt processing and time to first token | Planned | ~2027-01-02 |
| 8 | Structured output | Planned | ~2027-01-05 |
| 9 | Drafter speculation | Planned | ~2027-01-08 |
| 10 | Mixture-of-experts models | Planned | ~2027-01-12 |
| 11 | gpt-oss | Planned | ~2027-01-15 |
| 12 | Hybrid linear-attention models | Planned | ~2027-01-19 |
| 13 | Native compilation and deployment (GraalVM Native Image) | Planned | not yet scheduled |

*Dates are projections from the pace so far, revised at each phase gate, not commitments. Last revised at Phase 3's close (2026-12-16). Phase 4's date assumes the shared-read multi-row attention kernel works on its first design (the Phase 3 shared-KV mappings did not). If it misses, the fallback is drafting off at long context, which needs a gate amendment; Phase 4 and everything after it would move. Phase 13 is scheduled after Phase 5's gate, from its feasibility spike. Full roadmap: [docs/roadmap.md](docs/roadmap.md).*

What the measurements found along the way, including the hypotheses they disproved, is in the [research log](docs/research-log.md).

## Why ExpressoInference

Most local LLM engines can give different answers to the same question. The reason isn't randomness: the GPU adds numbers up in a different order depending on how busy it is or how the work happens to be split, and in floating-point arithmetic a different order can give a different result. One changed digit early in an answer changes every word after it.

ExpressoInference is built so that this can't happen. The same model, prompt and seed produce the same output, bit for bit, every time on the same machine, and the work in progress extends that guarantee to batched requests. That makes LLM output testable, debuggable and auditable in a way most engines can't offer, and the goal is to deliver it at the speed of the fastest engines on Apple Silicon.

The engine is built from scratch in Java: its own GPU runtime over Metal and Vulkan, its own quantized kernels, and a written numerical contract that every kernel is tested against: bit for bit wherever the contract fixes the order.

**[Read the technology explainer](docs/why-expresso.md)** for how it works, why it is hard, and where it stands today.

## Requirements

- **macOS 15 or later.** This is a minimum, not a recommendation. macOS 15 is the first release in which Metal's compiler lets floating-point contraction be switched off, and the engine's bit-exact, reproducible results depend on that: kernels compile in safe math mode with `fp contract(off)`. Older macOS is not supported, and there is no degraded mode.
  - **In 0.1.0** the device requirement below already implies this, because M4 Max Macs shipped with macOS 15 and can't run an earlier release.
  - **Later releases** that accept other Apple Silicon refuse to start below macOS 15.
- **Apple M4 Max** (40-core GPU), checked when a model opens.
- **JDK 25**, run with `--enable-native-access=ALL-UNNAMED`.

## Coordinates

| Artifact | Coordinate |
|---|---|
| Engine | `org.dynamisengine:expresso-inference:0.4.0` (GitHub release [`v0.4.0`](https://github.com/ljramones/ExpressoInference/releases/tag/v0.4.0); [release notes](docs/release-notes-0.4.0.md); 0.3.0: [notes](docs/release-notes-0.3.0.md); 0.2.0: [notes](docs/release-notes-0.2.0.md); 0.1.0: [notes](docs/release-notes-0.1.0.md)) |
| JPMS automatic module | `org.dynamisengine.expresso.inference` |
| Java package | `org.dynamisengine.nn.inference.llama31metal` (unchanged from NNJava) |

A consumer declares only the engine. Maven resolves the runtime transitively. Install the runtime bundles first (as `.github/scripts/install-bundles.sh` does), then the engine's bundle from the GitHub release: `sh install.sh` inside `expresso-inference-0.4.0-maven.zip`, after checking its SHA-256 against the release's `SHA256SUMS`.

| Runtime dependency | Version | Source |
|---|---|---|
| `org.dynamisengine:dynamis-ml-kernels-gpu`, `dynamis-ml-kernels-cpu` | `0.2.1` | [DynamisMLKernels](https://github.com/ljramones/DynamisMLKernels) GitHub release `v0.2.1` (LLM kernels shared with NNJava) |
| `org.dynamisengine:dynamis-gpu-api`, `dynamis-gpu-metal` | `2.1.0` | DynamisGPU GitHub release `v2.1.0`; qualification in [docs/runtime.md](docs/runtime.md) |
| `org.dynamisengine:vectrix-core` | `5.0.0` | Vectrix GitHub release `v5.0.0` |
| `org.dynamisengine:burr` | `0.1.0` | [Burr](https://github.com/ljramones/Burr) GitHub release `v0.1.0` (the Llama 3.1 tokenizer shared with NNJava; since 0.4.0) |

```xml
<dependency>
  <groupId>org.dynamisengine</groupId>
  <artifactId>expresso-inference</artifactId>
  <version>0.4.0</version>
</dependency>
```

```java
try (var model = LlamaModel.open(Path.of(gguf), 4096); var session = model.session()) {
    var tokenizer = model.tokenizer();
    int[] reply = session.generate(tokenizer.encode("The largest planet is", true, false), 32, 0.7, 401);
    System.out.println(tokenizer.decode(reply, false));
}
```

Run with `--enable-native-access=ALL-UNNAMED`. The Metal bridge is a native library inside the `dynamis-gpu-metal` JAR and is loaded from the classpath.

## Build

DynamisMLKernels, DynamisGPU, Vectrix and the shared `dynamis-parent` POM are published as GitHub release bundles in Maven repository layout. The install script downloads them, verifies their SHA-256 and installs them, as CI does:

```sh
MAVEN_REPOSITORY=~/.m2/repository .github/scripts/install-bundles.sh
mvn clean verify
```

The engine follows contract v2's summation orders: CI checks it against the llama.cpp references and byte for byte against the contract v2 engine capture (`4k-engine-v2`). Contract v2's attention kernels are the defaults: C2.4 decode attention for every pass of up to 16 rows, and C2.5 prefill attention for prefill-form segments of more than 48 rows (17–48 rows keep AttentionF16). `-Dexpresso.attention=f16` and `-Dexpresso.prefill=f16` select the 0.1.x AttentionF16 instead, and `LlamaModel.attentionKernels()` reports which kernels run.

The unit tests run without hardware. On a 40-core M4 Max with the qualified checkpoint, `mvn -Dnnjava.test.gguf=/absolute/path/model.gguf verify` also runs `PackedQuestionsHardwareTest`. The tokenizer parity check is described in [src/test/tokenizer/README.md](src/test/tokenizer/README.md).

After packaging, the public text example runs from this directory:

```sh
mvn package org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -DincludeScope=runtime -Dmdep.outputFile=target/runtime-cp.txt
EXPRESSO_CP="target/expresso-inference-0.4.0.jar:$(cat target/runtime-cp.txt)"
java --enable-native-access=ALL-UNNAMED -cp "$EXPRESSO_CP" examples/Generate.java "$GGUF" "The largest planet is"
```

## Releasing

Releases are GitHub Maven bundles, like the runtime. The script refuses to release while DynamisMLKernels is pinned to a commit (as it was during Phase 2a) or a dependency is a snapshot. In the release commit, set the version in `pom.xml` (the script refuses a `-SNAPSHOT`) and `project.build.outputTimestamp` to the release date. Then build against the verified runtime bundles in an isolated repository:

```sh
M2=$(mktemp -d)
MAVEN_REPOSITORY="$M2" .github/scripts/install-bundles.sh
scripts/package-release.sh -Dmaven.repo.local="$M2"
```

The script runs `mvn clean deploy` to a file repository in `target/release/repository` (further arguments go to Maven) and writes `target/release/expresso-inference-<version>-maven.zip`. The zip holds that repository (JAR, sources JAR, POM), `README.txt` listing the runtime bundles and their SHA-256, and `install.sh`. `target/release/SHA256SUMS` lists the zip and the JAR. The build is reproducible: two builds from one commit give identical assets, so run it twice in separate clones and compare `SHA256SUMS` before uploading. Consumers install the zip by its SHA-256, as `.github/scripts/install-bundles.sh` installs the runtime.

## Model and session contract

`LlamaModel.open(path, capacity)` selects FP16 weight reconstruction for prompt and append passes of more than 16 rows (the default since 0.2.0; `PrefillPrecision.PACKED` selects the fixed-order packed route, fast exact mode's prompt path). RoPE frequency factors, matrix dimensions, file type, tokenizer family, tensor count and expected quantized matrices are validated before opening Metal. Repacking preserves the original GGML codes and block parameters. The GGUF is memory-mapped and embeddings are dequantized on demand. The file backing the model must remain immutable for the model's lifetime.

On the native M4 Max, a single activation row through the two 14,336 × 4,096 Q4_K feed-forward up/gate matrices uses one dispatch when ordinary quantized routing selects SKINNY. The kernel keeps the FP16 rounding of the intermediate up result. A reproducible TILED selection keeps the separate projections. This single-row route applies with either prefill precision setting. The two independent real-checkpoint trials matched all 128 advancing output hashes and all nine retained full-vocabulary rows. The fresh-JVM reversed-order trial measured 46.05 tok/s with the original two calls and 48.99 tok/s with fusion.

For single-token decode on native Metal with a 40-core M4 Max, the Step 17 GPU runtime can specialize the Q4_K and Q6_K feed-forward down projection. It reads the resident packed 14,336-input × 4,096-output weights, adds the residual and writes FP16. The adapter uses the library’s fixed-dispatch factory for its private layer projections. Each model call submits its encoder once. Other callers can use the ordinary quantized factory for recordings that rebind buffers or change parameters. The model API and checkpoint layout stay compatible. The Step 16 experiment on this checkpoint measured 49.65 tok/s for stock and 51.90 tok/s with both down kernels at an occupied 4K context. All 129 checked logit hashes matched. The Q and attention output projections use their ordinary routing.

`PrefillPrecision.FP16_RECONSTRUCTION`, the default since 0.2.0 (Phase 2a decision D7), reconstructs weights to FP16 for prefill and append passes of more than 16 rows (up to the 512-row group; in 0.1.x it applied to 512-row groups only, under the name `ALLOW_FP16_AT_512`, now a deprecated alias). It applies only to finite-half-range-qualified layer matrices, through the model’s reusable scratch. Passes of 16 rows or fewer keep the packed SKINNY projections. It can change rounding compared with the packed path. The vocabulary projection stays packed. If the 112 MiB scratch cannot be allocated, the model falls back to packed projection. `reconstructionWeightCount()` reports how many weights can use the mode. Inputs, KV values and projection outputs inside the layers are FP16 in both modes.

Use `model.session()` to begin an empty sequence when the resident model has no live sessions. For multiple streams on the same weights, the owner can explicitly use `openSession(precision)` or fork a committed prefix. The Java thread that opens the model owns GPU access and closure. It runs session operations sequentially on the shared scratch. Separate model instances have independent page budgets. Closing a session releases its KV pages. Closing the model invalidates all its sessions, and the owner can retry closure after a device-drain timeout.

Invalid IDs, context capacity overflow and invalid output offsets are rejected before recording GPU work. For a staged batch, KV-pool exhaustion or a reported kernel-data error discards its tentative writes and leaves the committed sessions available. For an ordinary unstaged append, these recoverable errors close the affected session if other sessions are live. A failed unstaged append on the only live session retains the original whole-model cleanup behavior. Unexpected recording, submission and readback failures, including device failure, close the resident model.

- `session.prefill(ids)` appends input IDs and returns logits for the final input.
- `session.decode(id)` advances one token and returns all 128,256 logits.
- `session.append(ids, offsets...)` selects the zero-based rows of this input for which to return logits. Rows are increasing and an empty selection updates only the KV cache.
- `session.truncate(depth)` drops a suffix while retaining earlier KV pages.
- `session.generate(promptIds, maxNewTokens, temperature, seed, extraStops...)` samples on the host from complete FP32 logits. Temperature zero selects greedy decoding. The three native EOG IDs (end-of-text 128001, end-of-message 128008 and end-of-turn 128009) and explicit stop IDs end generation. The returned continuation and session position include the stop. The full requested prompt and token budget must fit the capacity.
- `LlamaModel.Sampler` maintains deterministic sampling state for token-by-token application loops, including continuation from already computed prefix logits.
- `model.tokenizer()` lazily loads checkpoint vocabulary and merges. Supply a caller-selected chat template if the application needs one.
- `model.loadTimes()` reports GGUF open and validation, matrix repacking, range checks, buffer upload including its wait, and total ready time. Since 0.3.0 every decode pipeline is created at load (`-Dexpresso.eagerPipelines=false` restores lazy creation). A warm load of the 8B Q4_K_M model takes about 15.4 s on an M4 Max, most of it the single-threaded repack of the GGUF weights; `matrixRepackNs` counts the per-weight repack only.

For a single-token append, the model batches its 64 checked query and key rotations in one submission. Each rotation writes an independent aligned error report. Completion surfaces the first failing operation in encoding order.

## Numerical evidence and limits

The original checkpoint sequence passed all nine frozen native logit checks in both modes. On three independent documents Step 12 selected 45 positions covering close decisions and decode after the reconstructed prefix. Packed and reconstructed NNJava each passed 43 of 45 native checks. Their worst KL divergences were 0.02174 and 0.02296 nats, respectively, against the declared 0.01 bound. Reconstructed and packed outputs passed all 45 pairwise tolerances; one top-token decision differed. The public default remains packed. Both routes retain the model-level limitations shown by these independent checks.

The production artifact contains the model, GPU graph, GGUF reader, range checker and tokenizer. The graph and reader were extracted from the previously verified real-checkpoint harness; profiling, frozen inputs and experimental server code stay outside the jar. The engine has no NNJava or training dependency. Performance figures are specific to the measured 40-core M4 Max.

## Public benchmarks

`python3 bench/run.py OUTPUT` regenerates the published tables (engine by depth, llama.cpp and MLX on the same machine, per-kernel floors, the accuracy gates) from SHA-256-pinned inputs, with the llama.cpp oracle built from a pinned source commit. See [bench/README.md](bench/README.md).

The first baseline, recorded on an M4 Max on 2026-12-09, is in [bench/results/2026-12-09-m4max](bench/results/2026-12-09-m4max/README.md). It measured decode at 61.5 tok/s at 4K and 38.0 tok/s at 32K, against 78.4 and 47.3 for llama.cpp and 88.9 and 49.8 for MLX.

## Observability

`LlamaModel.lastStep()` reports the most recent step's rows, wall time and GPU time (from the device's timestamps), and, while `profileDispatches(true)` is on, each dispatch's GPU time. `kvUsage()` reports the shared KV pool's pages in use and its high-water mark. `Session.lastGeneration()` reports the last `generate` call's time to first token, inter-token gaps and per-step GPU time. None of them changes a result.

Since 0.3.0, metrics are off by default and switch on with `-Dexpresso.metrics=true` or `model.collectMetrics(true)` between requests: `model.metrics()` returns running totals (prefill and decode time, bytes read and the fraction of the memory floor reached, slow steps, KV pages, admissions and refusals) and the last step, `Session.lastRequest()` the last request's figures, and five JFR events (`org.dynamisengine.expresso.Prefill`, `DecodeStep`, `Sampler`, `KvGrowth`, `Admission`) are recorded while a JFR recording enables them. `Session.lastReceipt()` returns a reproducibility receipt for the last request: engine and contract versions, numeric mode, sampling settings, execution settings, a digest of the prompt and, since 0.4.0, the tokenizer's identity (the GGUF tokenizer digest, the Burr version loaded and Burr's definition digest). Metrics read only values the host already holds after each step; with metrics on, the four frozen captures are byte-identical and the overhead is +0.069% of a 4K step.

## Hardware comparison through the packaged API

`examples/CheckpointRun.java` is an ordinary consumer of the installed public API. `scripts/checkpoint.py` compiles that consumer against the packaged JAR, checks the model SHA-256, and runs it under the inherited hardware benchmark lock. It records load and first-token timings, warm-file prompt ingestion, 128 advancing outputs, and greedy/seeded generation with EOS and stop checks. It verifies all frozen reference checks before timing, repeats sampling on the same seed, and checks that a foreign thread cannot acquire an idle session or advance or close the owner’s active model or session. It checks close, reuse and prefix truncation. The timed trajectories retain the same occupied 4K or 32K position between runs.

```sh
python3 scripts/with-benchmark-lock.py -- python3 scripts/checkpoint.py \
  --model "$GGUF" --tokens "$TOKEN_CSV" --depth 4096 --precision direct \
  --reference "$NATIVE_LOGITS" --runner-reference "$MATCHED_NNJAVA_LOGITS" \
  --cycles 4 --seconds 0 --out "$NEW_RESULT_DIRECTORY"
```

Choose a matching 4,224- or 32,896-row token CSV. Oracle captures use the naming scheme `logits-{position}.f32` with little-endian FP32 values. The native check covers prefix end and decode offsets 0, 63, 64 and 127, plus the four early 4K positions when those reference vectors exist. An optional same-precision NNJava capture must match bit for bit. A positive `--seconds` extends the teacher-forced cycles. `--generation-cycles` and `--generation-seconds` independently set the autoregressive interval. Each trajectory starts from the retained 4K/32K prefix and its last computed logits, uses temperature 0.7 with a recorded seed, and stops at 128 tokens or a native EOG. Every token is selected from the previous model output, fed back into the model and followed by a complete host logit copy. The rate uses actual tokens divided by generation-loop wall time, excluding prefix setup, truncation and CSV writes. The first selection time measures sampling from resident prefix logits; the first complete step also includes the decode of that sampled token. Per-cycle and per-token CSVs expose variation. `model.loadTimes()`, first-call measurement and prefix timing cover startup and time to the first prompt-conditioned logits separately. Machine state and context depth affect throughput.

### Opt-in private questions on a resident Metal model

The model owner can fork a committed prefix, stage private questions together, and deliver each request's full FP32 logits as soon as its own final token finishes. The existing exclusive `session()` and ordinary `prefill`, `append`, and `decode` remain available. `openSession(precision)` starts an independent sequence. `Session.fork(precision)` shares its parent's committed pages. A fork retains the parent's existing KV values and the precision decisions used to produce them. Its selected policy applies to new tokens. For packed weights throughout a sequence, ingest the prefix with `PACKED` and keep that policy on descendants. A caller that will allow reconstruction must enable it when opening the model.

```java
try (var model = LlamaModel.open(path, capacity);
     var prefix = model.session()) {
    prefix.append(documentIds);
    var packed = LlamaModel.PrefillPrecision.PACKED;
    try (var alice = prefix.fork(packed); var bob = prefix.fork(packed);
         var a = alice.question(aliceQuestionIds); var b = bob.question(bobQuestionIds)) {
        model.ingestQuestions(List.of(a, b));
        deliverToAlice(a.finish());
        deliverToBob(b.finish());
    }
}
```

A question owns a tentative copy-on-write sequence until `finish()` commits successfully. Closing the question cancels it and keeps that session's committed prefix available for retry. Closing the session cancels any pending question. As with other model operations, run these actions on the device owner thread. Caller-created tasks can send requests and cancellations to that thread. The caller chooses arrival grouping, the waiting deadline, and delivery order. When a staged batch runs out of KV pages, its pending handles are cancelled and the committed sessions can retry. An ordinary unstaged append that fails after reserving rows invalidates its affected stream. A device failure closes the resident model. All active sequences share the configured page pool. Account for private suffix pages and copies of a partly filled final prefix page when choosing capacity.

Short private prompts can share one checked GPU submission. Each branch carries separate positions, a causal attention context, and its KV writes. Each caller then finishes its last token independently. Groups larger than the 512-row workspace are processed in successive submissions. A single-token question goes directly to its final decode. Individual prompts of at least 512 tokens take the ordinary chunked prefill path so every complete 512-row chunk keeps that caller's precision decision. Combining individually short inputs never authorizes FP16 weight reconstruction. Different packed row counts can select different ordinary quantized GEMM reductions. Use individual session prefill when a test requires its exact original bit pattern. The qualification gate compares complete FP32 vocabulary logits to each caller’s ordinary session. Both vectors must be finite, maximum absolute difference at most 1, RMS difference at most 0.15, KL divergence at most 0.01 nats, and each highest-scoring token within the other vector’s top five. These are acceptance thresholds on the checked real-checkpoint fixtures. The projection kernels retain their existing per-operation contracts.

With the matching runtime and a qualified local M4 Max checkpoint, `mvn -Dnnjava.test.gguf=/absolute/path/model.gguf -Dtest=PackedQuestionsHardwareTest test` exercises the hardware path.
