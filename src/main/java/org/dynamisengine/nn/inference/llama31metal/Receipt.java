package org.dynamisengine.nn.inference.llama31metal;

import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Phase 3·O: the reproducibility receipt of one {@link LlamaModel.Session#generate} (roadmap Phase 3, "Observability
 * slice"; the base Phase 5b-1's receipt builds on). Its fields follow Phase 5b-1's list where the engine has the value
 * today:
 * <ul>
 *   <li>the engine and contract versions, and the numeric mode;</li>
 *   <li>the kernel bundle: DynamisMLKernels' version and shader manifest digest (the bits gates' manifest), and the
 *       DynamisGPU version;</li>
 *   <li>the model and tokenizer digests. The chat-template digest is null: the engine applies no template before Phase
 *       5b-2;</li>
 *   <li>Phase 5x: the tokenizer library (Burr) actually loaded, and its definition identity: the schema and the SHA-256 of
 *       the effective definition. {@code tokenizerDigest} keeps its 0.3.0 meaning (the raw GGUF {@code tokenizer.*}
 *       metadata in file order, without the chat template); the definition digest is Burr's and does not depend on
 *       metadata order, so the two never compare;</li>
 *   <li>the effective sampling settings after defaults (what the device sampler was given), the extra stop tokens and the
 *       logit bias's digest;</li>
 *   <li>execution details: capacity, the prefill pass size, the session's prefill precision, pipelining, the engine's
 *       routes, the kernel and runtime flags in force, the device fingerprint, and the OS version and build.</li>
 * </ul>
 * Plus the request itself: start position, prompt and output digests (SHA-256 of the token IDs as little-endian int32),
 * the token counts and the finish reason. Digests, not tokens, so a receipt can be logged without the prompt.
 * <p>
 * Not yet here (named for 5b-1): which internal route DynamisMLKernels took per dispatch (the receipt records its version,
 * manifest, flags and the device fingerprint, which select those routes), and a stop-string or cancellation reason.
 */
public record Receipt(String engineVersion, String contractVersion, LlamaModel.NumericMode numericMode,
                      String kernelLibraryVersion, String shaderManifestDigest, String gpuRuntimeVersion,
                      String modelDigest, String tokenizerDigest, String tokenizerLibraryVersion,
                      String tokenizerDefinitionSchema, String tokenizerDefinitionDigest, String chatTemplateDigest,
                      Sampling sampling, Execution execution, Request request) {
    public Receipt {
        Objects.requireNonNull(numericMode);
        Objects.requireNonNull(sampling);
        Objects.requireNonNull(execution);
        Objects.requireNonNull(request);
    }

    /**
     * The settings the device sampler drew with (contract v2, C2.7): temperature 0 is greedy, which the sampler runs as
     * temperature 0, top-k 0, top-p 1 and seed 0. {@code requestedTemperature} and {@code requestedSeed} are generate()'s
     * arguments. {@code logitBiasDigest}: SHA-256 of the bias vector the device adds (null: no bias).
     */
    public record Sampling(double requestedTemperature, long requestedSeed, float temperature, int topK, float topP, long seed,
                           int[] extraStops, String logitBiasDigest) {
        public Sampling { extraStops = extraStops.clone(); }
        @Override public int[] extraStops() { return extraStops.clone(); }
        @Override public boolean equals(Object o) {
            return o instanceof Sampling s && Double.compare(requestedTemperature, s.requestedTemperature) == 0 && requestedSeed == s.requestedSeed
                    && Float.compare(temperature, s.temperature) == 0 && topK == s.topK && Float.compare(topP, s.topP) == 0 && seed == s.seed
                    && Arrays.equals(extraStops, s.extraStops) && Objects.equals(logitBiasDigest, s.logitBiasDigest);
        }
        @Override public int hashCode() {
            return Objects.hash(requestedTemperature, requestedSeed, temperature, topK, topP, seed, Arrays.hashCode(extraStops), logitBiasDigest);
        }
        @Override public String toString() {
            return "Sampling[requestedTemperature=" + requestedTemperature + ", requestedSeed=" + requestedSeed + ", temperature=" + temperature
                    + ", topK=" + topK + ", topP=" + topP + ", seed=" + seed + ", extraStops=" + Arrays.toString(extraStops)
                    + ", logitBiasDigest=" + logitBiasDigest + "]";
        }
    }

    /**
     * How the request ran: {@code prefillPassRows}, the largest prompt pass (prompts run in passes of up to this many rows
     * from the session's position); {@code routes}, the engine's own route choices (attention kernels, the fused q|k|v,
     * single-row q|k|v and norm-prologue layers, the RoPE + KV fold and its layers in the last one-row step, the fused
     * up/gate, the FP16 reconstruction weights); {@code flags}, every {@code expresso.*}, {@code dynamismlkernels.*} and
     * {@code dynamisgpu.*} system property when the model opened (unset ones take the versions' defaults);
     * {@code device}, the adapter and DynamisGPU's device fingerprint.
     */
    public record Execution(int capacity, int prefillPassRows, LlamaModel.PrefillPrecision prefillPrecision, boolean pipelined,
                            Map<String, String> routes, Map<String, String> flags, String device, String os, String osBuild,
                            String javaRuntime) {
        public Execution {
            routes = Map.copyOf(routes);
            flags = Map.copyOf(flags);
        }
    }

    /** The request: where it started, its prompt and output (digests and counts), its limit and why it finished. */
    public record Request(int startPosition, int promptTokens, String promptDigest, int maxNewTokens, int generatedTokens,
                          String outputDigest, LlamaModel.FinishReason finishReason) {}

    /** The receipt as sorted {@code key=value} lines, for logs and scripts. */
    public String toText() {
        var m = new TreeMap<String, Object>();
        m.put("engine.version", engineVersion);
        m.put("contract", contractVersion);
        m.put("numeric.mode", numericMode);
        m.put("kernels.version", kernelLibraryVersion);
        m.put("kernels.shaderManifest", shaderManifestDigest);
        m.put("gpu.runtime.version", gpuRuntimeVersion);
        m.put("model.sha256", modelDigest);
        m.put("tokenizer.sha256", tokenizerDigest);
        m.put("tokenizer.library.version", tokenizerLibraryVersion);
        m.put("tokenizer.definition.schema", tokenizerDefinitionSchema);
        m.put("tokenizer.definition.sha256", tokenizerDefinitionDigest);
        m.put("chatTemplate.sha256", chatTemplateDigest);
        m.put("sampling.requestedTemperature", sampling.requestedTemperature());
        m.put("sampling.requestedSeed", sampling.requestedSeed());
        m.put("sampling.temperature", sampling.temperature());
        m.put("sampling.topK", sampling.topK());
        m.put("sampling.topP", sampling.topP());
        m.put("sampling.seed", sampling.seed());
        m.put("sampling.extraStops", Arrays.toString(sampling.extraStops));
        m.put("sampling.logitBias.sha256", sampling.logitBiasDigest());
        m.put("execution.capacity", execution.capacity());
        m.put("execution.prefillPassRows", execution.prefillPassRows());
        m.put("execution.prefillPrecision", execution.prefillPrecision());
        m.put("execution.pipelined", execution.pipelined());
        execution.routes().forEach((k, v) -> m.put("execution.route." + k, v));
        execution.flags().forEach((k, v) -> m.put("execution.flag." + k, v));
        m.put("execution.device", execution.device());
        m.put("execution.os", execution.os());
        m.put("execution.osBuild", execution.osBuild());
        m.put("execution.javaRuntime", execution.javaRuntime());
        m.put("request.startPosition", request.startPosition());
        m.put("request.promptTokens", request.promptTokens());
        m.put("request.prompt.sha256", request.promptDigest());
        m.put("request.maxNewTokens", request.maxNewTokens());
        m.put("request.generatedTokens", request.generatedTokens());
        m.put("request.output.sha256", request.outputDigest());
        m.put("request.finishReason", request.finishReason());
        var out = new StringBuilder();
        m.forEach((k, v) -> out.append(k).append('=').append(v).append('\n'));
        return out.toString();
    }
}
