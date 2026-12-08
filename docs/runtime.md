# Runtime dependency pin

The engine is measured and qualified against one DynamisGPU build. That build is not yet released, so it is published to a private repository under `1.15.0-step21-SNAPSHOT`.

| Artifact | Measured file | SHA-256 |
|---|---|---|
| `dynamis-gpu-api` | `dynamis-gpu-api-1.15.0-step18-rope-SNAPSHOT.jar` | `193397b3c067489e8e06867204ffa3d36885f42f537a4443dd27255a91f7292a` |
| `dynamis-gpu-metal` | `dynamis-gpu-metal-1.15.0-step17-SNAPSHOT.jar` | `9b4bc32619fb9f7db5226c5cb962ff74bb5be254c14e253077cdbf5aeeb66e83` |
| `dynamis-gpu-primitives` | `dynamis-gpu-primitives-step21-both.jar` | `6c914846fbc8859531cbe30902a0cf64570284b08dc85cb824ef34cae42af8fc` |
| `vectrix-core` 4.0.0 | Vectrix release `v4.0.0` | `4bd3e56803b85f3ba5c45b06222db474a0f889d4a10d9ea5156bd92904087ab4` |
| `vectrix-ml` 4.0.0 | Vectrix release `v4.0.0` | `7f48e791a1707ef991767b2db8903b29479a63a2d624a3a5c02e1f60bd4b32f5` |

These five files are the classpath recorded for the timed Step 22 to Step 24 runs. The three DynamisGPU files carried different snapshot labels during the experiments. Their classes, shaders and native Metal library are byte-identical to a build of DynamisGPU commit `102dea77528b16c2d7e69235a6b7fa4507eeec62`, which is on DynamisGPU `main`. The only difference is the `ModulePackages` attribute that the `jar` tool adds to `module-info.class` when it packages a classes directory.

All GPU kernels, shaders and the native bridge belong to DynamisGPU. ExpressoInference owns the model graph, GGUF reader, tokenizer, session and sampling orchestration.

Before a public release of ExpressoInference, DynamisGPU needs a release that contains commit `102dea77`. Moving to such a release changes the dependency version only. Re-run the logit gates and the paired benchmarks if the released kernels differ.
