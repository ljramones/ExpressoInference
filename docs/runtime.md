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
| 4K logits at positions 0, 63, 64, 511, 4095, 4096, 4159, 4160, 4223 | Byte-identical to the measured runtime; all llama.cpp gates pass |

The checkpoint is Llama 3.1 8B Instruct Q4_K_M, SHA-256 `667b0c19…`.
