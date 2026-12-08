# Migrating from `nnjava-gguf-metal`

The Llama 3.1 GGUF Metal engine left the NNJava repository. Its classes and public API are unchanged; only build coordinates and the JPMS automatic module name moved.

| Item | Before (NNJava `nnjava-gguf-metal`) | After (ExpressoInference) |
|---|---|---|
| Maven coordinate | `org.dynamisengine:nnjava-gguf-metal:0.1.0-SNAPSHOT` | `org.dynamisengine:expresso-inference:0.1.0-SNAPSHOT` |
| Source location | `NNJava/nnjava-gguf-metal/` | repository root |
| JAR file | `nnjava-gguf-metal-0.1.0-SNAPSHOT.jar` | `expresso-inference-0.1.0-SNAPSHOT.jar` |
| Automatic module name | `org.dynamisengine.nn.gguf.metal` | `org.dynamisengine.expresso.inference` |
| Java package and imports | `org.dynamisengine.nn.inference.llama31metal` | unchanged |
| Entry points | `LlamaModel.open(...)`, `Session`, `Sampler`, `LlamaTokenizer` | unchanged |
| Runtime | DynamisGPU `1.15.0-step18-rope-SNAPSHOT` (private; timed runs substituted the Step 17 metal and Step 21 primitives JARs), Vectrix 4.0.0 | Public DynamisGPU `1.17.1` and Vectrix `4.1.0` releases; then DynamisGPU `2.0.0-alpha.4`, Vectrix `5.0.0-alpha.2` and DynamisMLKernels (see [runtime.md](runtime.md)) |
| Test checkpoint property | `-Dnnjava.test.gguf=...` | unchanged |
| Benchmark launcher | `nnjava-gguf-metal/scripts/checkpoint.py` | `scripts/checkpoint.py` (now looks for `expresso-inference-*.jar`) |

Classpath callers change only their dependency or JAR path. Module-path callers replace `requires org.dynamisengine.nn.gguf.metal;` with `requires org.dynamisengine.expresso.inference;`.

The engine never depended on NNJava's reactor modules, so callers that only used the engine need no NNJava artifact. To feed a model built with NNJava into the engine, use NNJavaBridge.
