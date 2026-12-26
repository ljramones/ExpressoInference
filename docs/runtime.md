# Runtime dependency

| Artifact | Version | Source |
|---|---|---|
| `org.dynamisengine:dynamis-ml-kernels-gpu`, `dynamis-ml-kernels-cpu` | 0.1.1 | [DynamisMLKernels](https://github.com/ljramones/DynamisMLKernels) GitHub release `v0.1.1` (bundle SHA-256 `3db3de0728476adc…`) |
| `org.dynamisengine:dynamis-gpu-api`, `dynamis-gpu-metal` | 2.0.0 | DynamisGPU GitHub release `v2.0.0` (bundle SHA-256 `d067e34a94709a59…`) |
| `org.dynamisengine:vectrix-core` | 5.0.0 | Vectrix GitHub release `v5.0.0` (bundle SHA-256 `b68f1539d3c6d378…`) |

ExpressoInference owns the model graph, GGUF reader, the tokenizer's GGUF validation and adapter (since 0.4.0 the tokenizer itself is [Burr](https://github.com/ljramones/Burr)'s), session and sampling orchestration. DynamisMLKernels owns the LLM kernels and shaders (quantized GEMM, paged FP16 attention and KV cache, RoPE, norms, sampling); NNJava uses the same kernels and neither product depends on the other. DynamisGPU owns device access, general kernels and the native Metal bridge.

## DynamisGPU 2.0 qualification

DynamisGPU 2.0 moved the LLM kernels out of DynamisGPU (first into NNJava, then into DynamisMLKernels, unchanged). The engine port needed import changes and two API updates: Metal adapter selection through `GpuProvider.installed()`, and a fallback to separate up and gate projections when the fused Q4_K kernel reports `UNSUPPORTED`. It was qualified against the 1.17.1 runtime on 2026-12-08:

| Check | Result on DynamisGPU 2.0.0-alpha.4 |
|---|---|
| Unit tests, `PackedQuestionsHardwareTest` with the real checkpoint, tokenizer parity | Pass (2,660 encode and 5,320 decode comparisons) |
| Warmed 512-token prefill logits | One hash across all runs of both runtimes |
| 4K logits at nine positions | 63/63 retained vectors byte-identical to 1.17.1; all llama.cpp gates pass |
| 32K logits at five positions | 35/35 byte-identical to 1.17.1; all llama.cpp gates pass |

Paired timing (campaign 4): same machine and protocol as below, four ABBA pairs per workload. Positive means DynamisGPU 2.0 is faster.

| Workload | 1.17.1 (median) | 2.0 (median) | Change | 2.0 wins |
|---|---:|---:|---:|---:|
| 512-token prefill, tok/s | 748.5 | 753.0 | +0.60% | 4/4 |
| 4K decode, tok/s | 61.24 | 61.22 | −0.03% | 3/4 |
| 32K decode, tok/s | 32.88 | 31.91 | −2.96% | 0/4 |
| 32K prefix setup, tok/s | 345.9 | 334.8 | −3.20% | 0/4 |

**Correction (2026-12-08): the 32K cost in this table was mostly thermal.** Campaign 4 ran back to back, and this laptop throttles its GPU by 10–15% under sustained load. With a 90 s idle before every run (campaign 7, four ABBA pairs), the current stack is 0.95% slower than 1.17.1 at 32K decode (38.32 vs 38.69 tok/s) and 0.8% faster at 32K prefix setup, with byte-identical outputs. No code cause was found: the decode shaders are functionally identical, and the `attentionExp` branch NNJava `801165c` added is folded away. The investigation is in the split evidence (`32K-REGRESSION.md`). The move from NNJava's kernel modules to DynamisMLKernels changed no class or shader: all 410 GPU and 26 CPU JAR entries are byte-identical apart from Maven metadata, so these results carry over to the DynamisMLKernels build.

**Final releases (2026-12-08).** On Vectrix 5.0.0, DynamisGPU 2.0.0 and DynamisMLKernels 0.1.0:
- the unit tests, `PackedQuestionsHardwareTest` and tokenizer parity pass;
- all nine 4K positions pass the llama.cpp gates and are byte-identical to the qualified engine capture.

None of these releases changes a class or shader the engine uses relative to the alpha builds qualified above.

**DynamisMLKernels 0.1.1 (2026-12-08).** The only change is `AttentionF16`'s routing: the exact 256-key paged decode, byte-equal to the generic decode, now applies at every depth with 256-key ranges (4,097 to 262,144 keys), not only at the benchmarked depths. The 4K and 32K gate depths already used it, so their outputs are unchanged; other depths decode faster with the same results.

## DynamisGPU 1.17.1 (previous runtime)

Before the 2.0 port the engine ran on public DynamisGPU `1.17.1` (`dynamis-gpu-api`, `dynamis-gpu-metal`, `dynamis-gpu-primitives`; bundle SHA-256 `4f1287a4d00b539f…`) and Vectrix `4.1.0` (`ec7321e0e8c98859…`), with all GPU kernels in DynamisGPU.

### Qualification history

The engine's published performance and accuracy evidence (Steps 10–24) was measured on a private DynamisGPU build. Its classes, shaders and native library are byte-identical to DynamisGPU commit `102dea77`, which is part of releases 1.15.0 through 1.17.1.

| Artifact | Measured file | SHA-256 |
|---|---|---|
| `dynamis-gpu-api` | `dynamis-gpu-api-1.15.0-step18-rope-SNAPSHOT.jar` | `193397b3c067489e8e06867204ffa3d36885f42f537a4443dd27255a91f7292a` |
| `dynamis-gpu-metal` | `dynamis-gpu-metal-1.15.0-step17-SNAPSHOT.jar` | `9b4bc32619fb9f7db5226c5cb962ff74bb5be254c14e253077cdbf5aeeb66e83` |
| `dynamis-gpu-primitives` | `dynamis-gpu-primitives-step21-both.jar` | `6c914846fbc8859531cbe30902a0cf64570284b08dc85cb824ef34cae42af8fc` |
| `vectrix-core`, `vectrix-ml` | 4.0.0 release | `4bd3e568…`, `7f48e791…` |

Between `102dea77` and 1.17.1, the engine-facing code changed in `AttentionF16` (Metal attention staging chosen from compiled pipeline limits), `QuantizedGemm` (bounded fused projection dispatches), `GemmF16`, `PagedKvCache` and `Norms`, and the kernel shader sources were regenerated. The move to 1.17.1 was qualified against the measured runtime:

| Check | Result on 1.17.1 |
|---|---|
| Unit tests and `PackedQuestionsHardwareTest` with the real checkpoint | 8/8 pass, no source change needed |
| Warmed 512-token prefill logits, packed and FP16-reconstructed | One hash per precision across all 16 runs of both runtimes |
| 4K logits at positions 0, 63, 64, 511, 4095, 4096, 4159, 4160, 4223 | 63/63 retained vectors byte-identical to the measured runtime; all llama.cpp gates pass |
| 32K logits at positions 32767, 32768, 32831, 32832, 32895 | 35/35 byte-identical; all llama.cpp gates pass |

Paired timing: 40-core M4 Max on AC with sleep prevented, eight fresh JVMs per workload in ABBAABBA order, under the GPU lock (2026-12-08). Changes are 1.17.1 against the measured runtime; positive means 1.17.1 is slower.

| Workload | Measured runtime (median) | 1.17.1 (median) | Paired changes (four ABBA pairs) |
|---|---:|---:|---|
| 4K decode, ms/token | 16.22 | 16.46 | +2.46%, +2.61%, +0.15%, +0.57% |
| 32K decode, ms/token | 30.18 | 30.57 | +12.46% (first control run unusually fast), +1.33%, +0.29%, +0.19% |
| 512-token prefill with FP16 reconstruction, tok/s | 705.2 | 678.8 | −1.14%, −5.10%, −2.42%, −1.59% (1.17.1 slower in each pair) |
| 512-token prefill, packed, tok/s | 251.1 | 280.2 | Inconclusive: the machine was disturbed mid-workload (197–262 tok/s runs) |

Every 1.17.1 median lies within the measured runtime's run-to-run range. The direction is consistent, though: in quiet pairs 1.17.1 costs about 0.2–0.6% on decode and 1–5% on reconstructed prefill. Raw runs are in the split evidence (`evidence/10-dynamisgpu-1.17.1/campaign-3`).

The checkpoint is Llama 3.1 8B Instruct Q4_K_M, SHA-256 `667b0c19…`.
