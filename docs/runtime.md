# Runtime dependency

The engine runs on public releases:

| Artifact | Version | Source |
|---|---|---|
| `org.dynamisengine:dynamis-gpu-api`, `dynamis-gpu-metal`, `dynamis-gpu-primitives` | 1.17.1 | DynamisGPU GitHub release `v1.17.1` (bundle SHA-256 `4f1287a4d00b539f…`) |
| `org.dynamisengine:vectrix-core`, `vectrix-ml` | 4.1.0 | Vectrix GitHub release `v4.1.0` (bundle SHA-256 `ec7321e0e8c98859…`) |

All GPU kernels, shaders and the native Metal bridge belong to DynamisGPU. ExpressoInference owns the model graph, GGUF reader, tokenizer, session and sampling orchestration. DynamisGPU 2.0 moves the LLM kernels out of DynamisGPU, so this engine stays on the 1.x line until that ownership is settled.

## Qualification history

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
