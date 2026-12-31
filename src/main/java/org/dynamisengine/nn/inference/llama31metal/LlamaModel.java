package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.Objects;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.gpu.primitives.PagedKvCache;

/**
 * Resident Llama 3.1 8B Q4_K_M weights for native Metal. Sessions share immutable weights and reuse the device scratch on one owner thread. The thread that opens the model owns inference and closure.
 * Closing the session releases its pages for the next session.
 * The caller owns all returned FP32 logits. Text and token-ID callers use the same inference path.
 */
public final class LlamaModel implements AutoCloseable {
    /**
     * How prompt and append passes of more than 16 rows compute their projections. Passes of 16 rows or fewer always run
     * the packed SKINNY projections, so decode, verify and short appends are the same under every precision.
     */
    public enum PrefillPrecision {
        /** The packed quantized projections (TILED above 16 rows): a fixed order; fast exact mode's prompt path. */
        PACKED,
        /**
         * FP16 weight reconstruction for passes of 17-512 rows: each finite-half-range layer weight is unpacked to FP16 and
         * multiplied by the dense FP16 GEMM. The default since 0.2.0 (Phase 2a decision D7); it rounds differently from
         * {@link #PACKED}, so default-mode output bits differ from 0.1.x. The vocabulary projection stays packed.
         * @since 0.2.0
         */
        FP16_RECONSTRUCTION,
        /**
         * The same precision as {@link #FP16_RECONSTRUCTION}, under its 0.1.0 name (which then covered 512-row passes only).
         * @deprecated since 0.2.0; use {@link #FP16_RECONSTRUCTION}.
         */
        @Deprecated(since = "0.2.0")
        ALLOW_FP16_AT_512;

        /** Whether this precision reconstructs weights to FP16: {@link #FP16_RECONSTRUCTION} and its deprecated alias. */
        public boolean reconstructs() { return this != PACKED; }
    }
    /** Wall clock nanoseconds. The phase counters are contained in totalReadyNs. */
    public record LoadTimes(long totalReadyNs, long ggufOpenAndValidationNs, long matrixRepackNs,
                            long uploadAndWaitNs, long reconstructionRangeNs) {}
    /** The GPU time of one dispatch in a profiled step, by its kernel label. */
    public record DispatchTime(String label, long gpuNs) {}
    /**
     * One submitted step: the token rows it appended, the logit rows it read back, the wall time from building the
     * command to the returned logits, and the GPU execution time from the device's timestamps (-1 without them).
     * {@code dispatches} holds per-dispatch GPU times while {@link #profileDispatches(boolean)} is on, and is empty otherwise.
     */
    public record StepTiming(int rows, int outputRows, long wallNs, long gpuNs, List<DispatchTime> dispatches) {
        public StepTiming { dispatches = List.copyOf(dispatches); }
    }
    /** KV pages shared by all sessions: tokens per page, pages in the pool, pages in use now and the most ever in use. */
    public record KvUsage(int pageTokens, int poolPages, int usedPages, int highWaterPages) {}
    /** One KV pool growth (amendment C): pages before and after, and the time the step waited for it. */
    public record KvGrowth(int fromPages, int toPages, long pauseNs) {}
    /**
     * Timing of a session's last {@link Session#generate}: from the call to the first selected token (prompt
     * processing plus selection), then between consecutive selected tokens.
     * <p>
     * {@code stepGpuNs[i]} is the GPU time of the step that drew token i, from the device's timestamps (-1 without them).
     * For token 0 that is the prompt's last pass only, not the prefill passes before it. {@code stepDispatches} holds
     * each such step's per-dispatch times while {@link LlamaModel#profileDispatches(boolean)} is on, and is empty otherwise.
     */
    public record GenerationTiming(long timeToFirstTokenNs, long[] interTokenNs, long[] stepGpuNs,
                                   List<List<DispatchTime>> stepDispatches) {
        public GenerationTiming {
            interTokenNs = interTokenNs.clone();
            stepGpuNs = stepGpuNs.clone();
            stepDispatches = stepDispatches.stream().map(List::copyOf).toList();
        }
        /** Without per-step GPU times (the record before Phase 3). */
        public GenerationTiming(long timeToFirstTokenNs, long[] interTokenNs) {
            this(timeToFirstTokenNs, interTokenNs, new long[0], List.of());
        }
        @Override public long[] interTokenNs() { return interTokenNs.clone(); }
        @Override public long[] stepGpuNs() { return stepGpuNs.clone(); }
    }

    /**
     * Phase 3·O: why a {@link Session#generate} ended. {@code END_TOKEN}: the checkpoint's end-of-text, end-of-message or
     * end-of-turn token (it takes precedence when a token is also an extra stop); {@code STOP_TOKEN}: one of the caller's
     * extra stop tokens; {@code LENGTH}: maxNewTokens reached (or zero); {@code FAILED}: the call threw.
     */
    public enum FinishReason { END_TOKEN, STOP_TOKEN, LENGTH, FAILED }

    /**
     * Phase 3·O: one one-row step that ran the vocabulary head. {@code generate}: a generate() step, whose wall time is the
     * time since the previous token was read back (with pipelining, the effective step time); otherwise a decode()/append()
     * step, whose wall time is {@link StepTiming#wallNs()}. GPU time from the command buffer's timestamps (-1 without);
     * host gap = wall - GPU (-1 without GPU time); {@code slow}: wall above 105% of the rolling median of the previous 64
     * steps of the same kind (once 16 are in). {@code bytes}: the weights plus the KV its row reads ({@code keys} keys);
     * {@code bandwidthGBps} = bytes / wall, and {@code floorFraction} that over the reference read bandwidth
     * ({@code -Dexpresso.metrics.referenceGBps}, default 498.7).
     */
    public record StepMetrics(boolean generate, int keys, long wallNs, long gpuNs, long hostGapNs, boolean slow, long bytes,
                              double bandwidthGBps, double floorFraction) {}

    /**
     * Phase 3·O: one {@link Session#generate}, summarized from the times it already records ({@link GenerationTiming}).
     * Prompt tok/s = prompt tokens / time to first token. Inter-token percentiles are nearest-rank (the bench's rule) over
     * the times between consecutive tokens; -1 with fewer than two tokens. Decode wall, GPU and host gap cover the steps
     * that drew tokens 1.. (GPU and gap -1 without timestamps); bytes, bandwidth and floor fraction as {@link StepMetrics},
     * summed over those steps.
     */
    public record RequestMetrics(int startPosition, int promptTokens, int generatedTokens, FinishReason finishReason,
                                 boolean pipelined, long timeToFirstTokenNs, double promptTokensPerSecond,
                                 long interTokenP50Ns, long interTokenP95Ns, long interTokenP99Ns, double decodeTokensPerSecond,
                                 long decodeWallNs, long decodeGpuNs, long decodeHostGapNs, int slowSteps,
                                 long decodeBytes, double bandwidthGBps, double floorFraction) {}

    /**
     * Phase 3·O: the model's metrics (roadmap Phase 3, "Observability slice"), a plain record with no dependencies, for
     * callers to export to Prometheus, OpenTelemetry or logs themselves. Counters cover the work done while metrics were
     * collected; {@code kv}, {@code kvGrowths}, {@code kvGrowthPauseNs} and {@code refusals} cover everything since the model
     * opened.
     * <ul>
     *   <li>requests: generate() calls, their prompt and generated tokens;</li>
     *   <li>prefill: passes of more than one row (and generate()'s prompt passes), their rows, wall and GPU time;</li>
     *   <li>decode: one-row steps that ran the head (generate() and logits steps), their wall, GPU time and bytes read, slow
     *       steps; {@code kvAppends}: one-row passes with no logits (generate()'s last append); {@code discardedSteps}:
     *       pipelined steps submitted past a stop;</li>
     *   <li>the last decode step and the rolling medians (generate() steps and logits steps, with their window sizes);</li>
     *   <li>efficiency: the reference read bandwidth, the weight bytes per step and KV bytes per key;</li>
     *   <li>KV: usage, pages admitted ahead of written positions now ({@code admittedPages}), growths and their total pause,
     *       admissions, pages admitted by them, admission refusals, and every KV refusal ({@code refusals});</li>
     *   <li>the last generate() on any session.</li>
     * </ul>
     */
    public record MetricsSnapshot(boolean collecting, long requests, long promptTokens, long generatedTokens,
                                  long prefillPasses, long prefillRows, long prefillWallNs, long prefillGpuNs,
                                  long decodeSteps, long decodeWallNs, long decodeGpuNs, long decodeBytes, long slowSteps,
                                  long kvAppends, long discardedSteps,
                                  StepMetrics lastStep, long generateMedianNs, int generateWindow, long logitsMedianNs, int logitsWindow,
                                  double referenceGBps, long weightBytesPerStep, long kvBytesPerToken,
                                  KvUsage kv, int admittedPages, int kvGrowths, long kvGrowthPauseNs, long admissions, long pagesAdmitted,
                                  long admissionRefusals, long refusals, RequestMetrics lastRequest) {
        /** Free KV pages now. */
        public int kvFreePages() { return kv.poolPages() - kv.usedPages(); }
        /** Bytes read per wall second over every decode step, GB/s. */
        public double decodeBandwidthGBps() { return decodeWallNs > 0 ? (double) decodeBytes / decodeWallNs : 0; }
        /** {@link #decodeBandwidthGBps()} over the reference read bandwidth: the fraction of the memory floor reached. */
        public double decodeFloorFraction() { return decodeBandwidthGBps() / referenceGBps; }
    }

    private final Thread owner = Thread.currentThread();
    private final Gguf file;
    private final GpuDevice device;
    /** Non-null with -Dexpresso.countAllocations=true (Phase 2b's zero-allocation gate). */
    AllocationCounter allocations;
    private final MetalGraph graph;
    private final int capacity;
    private final LoadTimes times;
    private final Set<Session> sessions = new HashSet<>();
    private final PrefillPrecision loadPrecision;
    private boolean closed;
    private LlamaTokenizer tokenizer;
    /** Phase 3·O: the metrics recorder (created on first use) and whether steps are recorded now (off by default). */
    private Metrics recorder;
    private boolean collecting;
    /** Phase 3·O receipt: the kernel and route flags when the model opened (the libraries read theirs at load). */
    private final java.util.Map<String, String> flags = Identity.flags(System.getProperties());
    /** Phase 3·O receipt: digests and the device fingerprint, computed when a receipt first asks. */
    private String modelDigest, tokenizerDigest, deviceFingerprint;

    /**
     * The numeric mode (contract v2). {@code -Dexpresso.numeric=fast-exact} makes {@link #FAST_EXACT} the default of
     * the opens that don't name a mode (for benchmarks and checkpoint tools).
     */
    public enum NumericMode {
        /** The fastest kernels for this device; the same bits on this device, OS and driver build. The default. */
        DEFAULT,
        /**
         * Fast exact (C2.8): the same bits on every device. Decode runs C2.1 SKINNY, C2.4 attention and fixed-order
         * norms and epilogues; prompts run the packed precision with the fixed-order portable flash (D7), so prompt
         * processing is slower. Decode stays within 15% of default mode (D8).
         */
        FAST_EXACT;

        static NumericMode fromProperty() {
            String value = System.getProperty("expresso.numeric", "default");
            return switch (value) {
                case "default" -> DEFAULT;
                case "fast-exact" -> FAST_EXACT;
                default -> throw new IllegalArgumentException("expresso.numeric must be default or fast-exact: " + value);
            };
        }
    }

    public static LlamaModel open(Path gguf, int capacity) throws IOException {
        return open(gguf, capacity, NumericMode.fromProperty());
    }

    /** Opens in {@code mode}: default mode prefills with FP16 reconstruction (D7), fast exact with the packed precision. */
    public static LlamaModel open(Path gguf, int capacity, NumericMode mode) throws IOException {
        Objects.requireNonNull(mode);
        return open(gguf, capacity, mode == NumericMode.FAST_EXACT ? PrefillPrecision.PACKED : PrefillPrecision.FP16_RECONSTRUCTION, mode);
    }

    /** Opens with {@code precision}; under {@code -Dexpresso.numeric=fast-exact}, fast exact with the packed precision. */
    public static LlamaModel open(Path gguf, int capacity, PrefillPrecision precision) throws IOException {
        Objects.requireNonNull(precision);
        var mode = NumericMode.fromProperty();
        return open(gguf, capacity, mode == NumericMode.FAST_EXACT ? PrefillPrecision.PACKED : precision, mode);
    }

    /**
     * Opens with KV pools that start with pages for {@code initialTokens} and grow geometrically up to {@code capacity}
     * (Phase 2b, amendment C): for requests whose maximum length isn't known. {@link #open(Path, int, NumericMode)}
     * reserves the whole capacity up front instead. Each growth pauses the step that triggers it ({@link #kvGrowths()}).
     */
    public static LlamaModel openGrowing(Path gguf, int capacity, int initialTokens, NumericMode mode) throws IOException {
        return openGrowing(gguf, capacity, initialTokens, Long.MAX_VALUE, mode);
    }

    /**
     * As {@link #openGrowing(Path, int, int, NumericMode)}, with every session's KV together held under {@code kvCeilingBytes}
     * (Phase 2b): growth stops there, and {@link Session#admit} and passes that would need more refuse with
     * {@link KvCapacityException}. {@code capacity} still bounds one sequence's positions.
     */
    public static LlamaModel openGrowing(Path gguf, int capacity, int initialTokens, long kvCeilingBytes, NumericMode mode) throws IOException {
        Objects.requireNonNull(mode);
        return open(gguf, capacity, initialTokens, kvCeilingBytes, mode == NumericMode.FAST_EXACT ? PrefillPrecision.PACKED : PrefillPrecision.FP16_RECONSTRUCTION, mode);
    }

    /** The KV growths so far, oldest first. */
    public synchronized List<KvGrowth> kvGrowths() { requireOpen(); return graph.growths(); }

    private static LlamaModel open(Path gguf, int capacity, PrefillPrecision precision, NumericMode mode) throws IOException {
        return open(gguf, capacity, capacity, Long.MAX_VALUE, precision, mode);
    }

    private static LlamaModel open(Path gguf, int capacity, int initialTokens, long kvCeilingBytes, PrefillPrecision precision, NumericMode mode) throws IOException {
        Objects.requireNonNull(precision);
        long start = System.nanoTime();
        var file = Gguf.open(gguf);
        GpuDevice device = null;
        try {
            validate(file, capacity);
            long openNs = System.nanoTime() - start;
            var adapter = GpuProvider.installed().stream().filter(provider -> provider.backend() == Backend.METAL)
                    .flatMap(provider -> provider.adapters().stream()).filter(a -> a.name().equals("Apple M4 Max"))
                    .findFirst().orElseThrow(() -> new UnsupportedOperationException("This adapter requires native Apple M4 Max Metal"));
            device = adapter.open();
            var counter = AllocationCounter.enabled() ? new AllocationCounter() : null;
            if (counter != null) device = counter.wrap(device);
            boolean allow = precision.reconstructs();
            var opened = device;
            // fast exact: every kernel is created in the reproducible scope (KitOptions), which fixes its order
            var graph = mode == NumericMode.FAST_EXACT
                    ? new org.dynamisengine.gpu.api.compute.kit.KitOptions(true, false).call(() -> new MetalGraph(opened, file, capacity, initialTokens, kvCeilingBytes, false, true))
                    : new MetalGraph(device, file, capacity, initialTokens, kvCeilingBytes, allow, false);
            graph.prefillReconstruction(allow);
            var times = new LoadTimes(System.nanoTime()-start, openNs, graph.repackNs(), graph.uploadNs(), graph.rangeNs());
            var model = new LlamaModel(file, device, graph, capacity, times, precision);
            model.allocations = counter;
            if (Metrics.enabledByProperty()) model.collectMetrics(true);   // Phase 3·O, -Dexpresso.metrics=true
            return model;
        } catch (RuntimeException | Error failure) {
            try {
                if (device != null) device.close();
            } catch (RuntimeException | Error closing) {
                failure.addSuppressed(closing);
            } finally {
                file.close();
            }
            throw failure;
        }
    }

    private LlamaModel(Gguf file, GpuDevice device, MetalGraph graph, int capacity, LoadTimes times, PrefillPrecision precision) {
        this.loadPrecision = precision;
        this.file = file;
        this.device = device;
        this.graph = graph;
        this.capacity = capacity;
        this.times = times;
    }

    static void validate(Gguf f, int capacity) {
        int width = MetalGraph.D, ffn = MetalGraph.F, vocab = MetalGraph.VOCAB;
        if (!f.text("general.architecture").equals("llama") || !f.text("general.type").equals("model")
                || f.integer("general.file_type") != 15 || f.integer("general.quantization_version") != 2
                || f.integer("llama.block_count") != 32 || f.integer("llama.embedding_length") != width
                || f.integer("llama.feed_forward_length") != ffn || f.integer("llama.attention.head_count") != 32
                || f.integer("llama.attention.head_count_kv") != 8 || f.integer("llama.rope.dimension_count") != 128
                || f.integer("llama.vocab_size") != vocab || f.tensorCount() != 292
                || !f.text("tokenizer.ggml.pre").equals("llama-bpe") || !f.text("tokenizer.ggml.model").equals("gpt2"))
            throw new IllegalArgumentException("Expected the supported Llama 3.1 8B Q4_K_M GGUF mapping");
        if (capacity <= 0 || capacity > f.integer("llama.context_length") || capacity > 131072)
            throw new IllegalArgumentException("Context capacity is outside the supported model range");
        if (f.integer("tokenizer.ggml.bos_token_id") != 128000 || f.integer("tokenizer.ggml.eos_token_id") != 128009)
            throw new IllegalArgumentException("Unexpected tokenizer BOS or EOS ID");
        f.checkLlamaSpecialTokens();
        double eps=f.decimal("llama.attention.layer_norm_rms_epsilon");
        if (!(eps>0 && Float.isFinite((float)eps)) || f.decimal("llama.rope.freq_base") != 500000.0)
            throw new IllegalArgumentException("Unsupported RoPE base or invalid RMSNorm epsilon");
        requireTensor(f,"token_embd.weight",vocab,width,2,12);
        requireTensor(f,"output.weight",vocab,width,2,14);
        requireTensor(f,"output_norm.weight",1,width,1,0);
        requireTensor(f,"rope_freqs.weight",1,64,1,0);
        for (float factor:f.floats("rope_freqs.weight"))
            if (!(factor>0 && Float.isFinite(factor))) throw new IllegalArgumentException("Invalid RoPE frequency factor");
        for (int i=0;i<32;i++) {
            String b="blk."+i+".";
            requireTensor(f,b+"attn_norm.weight",1,width,1,0);
            requireTensor(f,b+"ffn_norm.weight",1,width,1,0);
            requireTensor(f,b+"attn_q.weight",width,width,2,12);
            requireTensor(f,b+"attn_k.weight",1024,width,2,12);
            requireTensor(f,b+"attn_v.weight",1024,width,2,12,14);
            requireTensor(f,b+"attn_output.weight",width,width,2,12);
            requireTensor(f,b+"ffn_up.weight",ffn,width,2,12);
            requireTensor(f,b+"ffn_gate.weight",ffn,width,2,12);
            requireTensor(f,b+"ffn_down.weight",width,ffn,2,12,14);
        }
    }

    private static void requireTensor(Gguf f, String name, int rows, int cols, int rank, int... types) {
        var t=f.tensor(name);
        if (t.rows()!=rows || t.cols()!=cols || t.rank()!=rank || Arrays.stream(types).noneMatch(id -> id==t.typeId()))
            throw new IllegalArgumentException("Unsupported shape or data type for "+name);
    }

    public int vocabularySize() { return MetalGraph.VOCAB; }
    public int capacity() { return capacity; }
    public LoadTimes loadTimes() { return times; }
    /** Timing of the most recently submitted step on any session, or null before the first. */
    public synchronized StepTiming lastStep() { requireOpen(); return graph.lastStep(); }
    /** Current and peak KV page use across all sessions. */
    public synchronized KvUsage kvUsage() { requireOpen(); return graph.kvUsage(); }
    /**
     * Record per-dispatch GPU times for later steps ({@link StepTiming#dispatches()}). Metal then gives every dispatch
     * its own encoder, so profiled steps run slower; the results are unchanged.
     */
    public synchronized void profileDispatches(boolean enabled) { requireOpen(); graph.profileDispatches(enabled); }

    /**
     * Phase 3 decode pipelining, on by default ({@code -Dexpresso.pipeline=false} turns it off at load): generate()
     * submits each step before it reads the previous step's token, which the next step gathers on the device. Tokens,
     * KV and every later logit are bit-identical either way. Set between requests.
     */
    public synchronized void pipelineGenerate(boolean enabled) { requireOpen(); graph.pipelineGenerate(enabled); }

    /** Whether generate() pipelines its steps now. */
    public synchronized boolean pipelinesGenerate() { requireOpen(); return graph.pipelining(); }

    /**
     * Phase 3·O observability (roadmap Phase 3, "Observability slice"): records per-step, per-request and KV metrics
     * ({@link #metrics()}), each generate()'s summary and receipt ({@link Session#lastRequest()},
     * {@link Session#lastReceipt()}), and JFR events (prefill, decode step, sampler, KV growth, admission) while a recording
     * enables them. Off by default; {@code -Dexpresso.metrics=true} opens models collecting. Set between requests.
     * <p>
     * Collecting changes no bit, dispatch, buffer or order: it reads only what the host already holds after each step
     * (the step's {@link StepTiming}, generate()'s token times, the drawn token, the KV pool's counters), takes no
     * timestamps of its own and never touches the device. Per-dispatch profiling ({@link #profileDispatches}) stays a
     * separate diagnostic, off by default.
     */
    public synchronized void collectMetrics(boolean enabled) {
        requireOpen();
        if (enabled) {
            var m = recorder();
            m.enableEvents();
            m.growthsSeen = graph.growthCount();   // growths while not collecting aren't reported as events later
        }
        collecting = enabled;
    }

    /** Whether the model collects metrics now. */
    public synchronized boolean collectsMetrics() { requireOpen(); return collecting; }

    /** Phase 3·O: a snapshot of the model's metrics ({@link MetricsSnapshot}); counters are zero if never collected. */
    public synchronized MetricsSnapshot metrics() {
        requireOpen();
        var m = recorder();
        var kv = graph.kvUsage();
        var growths = graph.growths();
        long pause = 0;
        for (var g : growths) pause += g.pauseNs();
        int admitted = 0;
        for (var s : sessions) admitted += Math.max(0, s.sequence.pages().length - Math.ceilDiv(s.sequence.tokens(), kv.pageTokens()));
        return new MetricsSnapshot(collecting, m.requests, m.promptTokens, m.generatedTokens,
                m.prefillPasses, m.prefillRows, m.prefillWallNs, m.prefillGpuNs,
                m.decodeSteps, m.decodeWallNs, m.decodeGpuNs, m.decodeBytes, m.slowSteps, m.kvAppends, m.discardedSteps,
                m.lastStep(), m.generateMedianNs(), m.generateWindowSize(), m.logitsMedianNs(), m.logitsWindowSize(),
                m.referenceGBps(), m.weightBytes(), m.kvBytesPerToken(),
                kv, admitted, growths.size(), pause, m.admissions, m.pagesAdmitted, m.admissionRefusals, graph.refusals(), m.lastRequest);
    }

    private Metrics recorder() {
        if (recorder == null) {
            recorder = new Metrics(file.weightBytes(), Metrics.KV_BYTES_PER_TOKEN, Metrics.referenceFromProperty());
            recorder.growthsSeen = graph.growthCount();
        }
        return recorder;
    }

    /** Phase 3·O: records the pass that just completed ({@link MetalGraph#lastStep()}); keys -1 for a pass over several sessions. */
    private void observePass(int keys) {
        var step = graph.lastStep();
        recorder.pass(step.rows(), step.outputRows(), keys, step.wallNs(), step.gpuNs());
        observeGrowths();
    }

    /** Phase 3·O: KV growths since the last look, as events (growths happen inside a step's submission). */
    private void observeGrowths() {
        for (int n = graph.growthCount(); recorder.growthsSeen < n; ) recorder.growth(graph.growth(recorder.growthsSeen++));
    }

    /**
     * Phase 3·O receipt: the SHA-256 of the GGUF file, hex (the checkpoint's content address). Computed the first time
     * it's asked for, by reading the whole file once (seconds for the 8B checkpoint), then kept.
     */
    public synchronized String modelDigest() {
        requireOpen();
        if (modelDigest == null) modelDigest = java.util.HexFormat.of().formatHex(file.sha256());
        return modelDigest;
    }

    private String tokenizerDigest() {
        if (tokenizerDigest == null) tokenizerDigest = java.util.HexFormat.of().formatHex(file.tokenizerSha256());
        return tokenizerDigest;
    }

    private String deviceFingerprint() {
        if (deviceFingerprint == null) deviceFingerprint = Identity.device(device);
        return deviceFingerprint;
    }

    /** Phase 3·O: what a generate() leaves for its receipt, captured when it ends (cheap); digests come when asked for. */
    private record RequestRecord(int startPosition, int[] prompt, int maxNewTokens, int[] output, FinishReason reason,
                                 double temperature, long seed, org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings,
                                 int[] stops, LogitBias bias, boolean pipelined, java.util.Map<String, String> routes) {}

    private Receipt receipt(RequestRecord r, PrefillPrecision precision) {
        var s = r.settings();
        var sampling = new Receipt.Sampling(r.temperature(), r.seed(), s.temperature(), s.topK(), s.topP(), s.seed(), r.stops(),
                r.bias() == null ? null : Identity.sha256(r.bias().deviceBytes()));
        var execution = new Receipt.Execution(capacity, MetalGraph.BATCH, precision, r.pipelined(), r.routes(), flags,
                deviceFingerprint(), System.getProperty("os.name") + " " + System.getProperty("os.version") + " " + System.getProperty("os.arch"),
                Identity.osBuild(), Runtime.version() + " (" + System.getProperty("java.vm.vendor") + ")");
        var request = new Receipt.Request(r.startPosition(), r.prompt().length, Identity.sha256(r.prompt()), r.maxNewTokens(),
                r.output().length, Identity.sha256(r.output()), r.reason());
        return new Receipt(Identity.engineVersion(), Identity.CONTRACT, numericMode(), Identity.kernelLibraryVersion(),
                Identity.shaderManifestDigest(), Identity.gpuRuntimeVersion(), modelDigest(), tokenizerDigest(), null,
                sampling, execution, request);
    }

    /** Test hook (Phase 3 pipelining): the device gather's FP16 embedding rows for {@code ids}, row t at 2 * 4096 * t. */
    synchronized byte[] gatherEmbeddings(int[] ids) { requireOpen(); return graph.gatherEmbeddings(ids); }

    /** Test hook (the sampler race, 2026-12-14): the device sampler's ring counters. */
    synchronized org.dynamisengine.nn.gpu.primitives.Sampler.RingStats samplerRing() { requireOpen(); return graph.samplerRing(); }

    /** Test hook: pipelined steps that waited for the step in flight to signal (-Dexpresso.test.retirementWindow=true). */
    synchronized long retirementWindowWaits() { requireOpen(); return graph.retirementWindowWaits(); }

    /** Test hook: the FP16 embedding row the unpipelined input path uploads for {@code id} (host dequantize, then RNE). */
    synchronized byte[] hostEmbedding(int id) {
        requireOpen();
        var b = java.nio.ByteBuffer.allocate(2 * 4096).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (float value : file.embedding(id)) b.putShort(Float.floatToFloat16(value));
        return b.array();
    }
    /** Phase 2a instrument: projection input capture (package-private; null switches it off). */
    synchronized void captureProjections(MetalGraph.ProjectionCapture capture) { requireOpen(); graph.captureProjections(capture); }
    /** Number of immutable weight matrices qualified for FP16 reconstruction (passes of 17-512 rows); 0 under PACKED. */
    public synchronized int reconstructionWeightCount() { requireOpen(); return graph.directWeights(); }

    /**
     * The attention kernels this model runs: {@code "decode=c24, prefill=c25"} by default (contract v2, 0.2.0), with
     * {@code f16} where {@code -Dexpresso.attention} / {@code -Dexpresso.prefill} select AttentionF16 or the device lacks
     * the contract v2 kernel.
     */
    public synchronized String attentionKernels() { requireOpen(); return "decode=" + graph.attentionMode() + ", prefill=" + graph.prefillMode(); }

    /** The numeric mode this model was opened in. */
    public synchronized NumericMode numericMode() { requireOpen(); return graph.fastExact() ? NumericMode.FAST_EXACT : NumericMode.DEFAULT; }
    public synchronized LlamaTokenizer tokenizer() {
        requireOpen();
        if (tokenizer == null) tokenizer = LlamaTokenizer.from(file);
        return tokenizer;
    }
    public synchronized Session session() {
        requireOpen();
        if (!sessions.isEmpty()) throw new IllegalStateException("Close the live sessions before opening another");
        return openSession(loadPrecision);
    }

    /** Opt in to an independent session sharing this model's page pool and owner thread, with the default seed 0. */
    public synchronized Session openSession(PrefillPrecision precision) {
        return openSession(precision, DEFAULT_SEED);
    }

    /**
     * Opt in to an independent session with its own default seed: {@link Session#generate(int[], int, double)} draws
     * with it, and its forks derive theirs from it (Phase 2b, restated 2026-12-11).
     */
    public synchronized Session openSession(PrefillPrecision precision, long seed) {
        requireOpen();
        checkPrecision(precision);
        return register(graph.sequence(), precision, seed);
    }

    /** A root session's default seed unless one is given. */
    public static final long DEFAULT_SEED = 0;

    /**
     * The default seed of a session's n-th fork (n from 1): SplitMix64's finalizer of {@code parent + n * 0x9E3779B97F4A7C15}.
     * Forks without explicit seeds draw differently; the same parent seed and fork number give the same seed.
     */
    static long forkSeed(long parent, int fork) {
        long z = parent + fork * 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    private void checkPrecision(PrefillPrecision precision) {
        Objects.requireNonNull(precision);
        if (precision.reconstructs() && !loadPrecision.reconstructs()) {
            throw new IllegalArgumentException("This model was opened for packed weights only");
        }
    }

    private Session register(PagedKvCache.Sequence seq, PrefillPrecision precision, long seed) {
        Session session = new Session(seq, precision, seed);
        sessions.add(session);
        return session;
    }

    /**
     * Ingest the private rows of ready requests. Each owner calls PendingQuestion.finish() to independently
     * receive the last token's logits. Closing a handle discards its tentative KV writes. No deadline or
     * automatic queue is imposed. A model-owner thread may batch requests with independent prefixes.
     */
    public synchronized void ingestQuestions(List<PendingQuestion> questions) {
        requireOpen();
        List<PendingQuestion> inputs = List.copyOf(questions);
        Set<PendingQuestion> unique = new HashSet<>();
        for (var q : inputs) {
            if (q.model() != this || !unique.add(q)) throw new IllegalArgumentException("Foreign or duplicate question");
            if (q.state == QuestionState.COMPLETE) throw new IllegalStateException("Question already delivered");
        }
        var pack = new ArrayList<PendingQuestion>();
        int rows = 0;
        try {
            for (var q : inputs) {
                if (q.state != QuestionState.NEW) continue;
                int privateRows = q.ids.length - 1;
                // Whole chunks use the ordinary per-session selector, including a final 512-row chunk.
                if (q.ids.length >= MetalGraph.BATCH || privateRows == 0) continue;
                if (rows + privateRows > MetalGraph.BATCH) {
                    ingestGroup(pack);
                    pack.clear();
                    rows = 0;
                }
                pack.add(q);
                rows += privateRows;
            }
            if (!pack.isEmpty()) ingestGroup(pack);
        } catch (RuntimeException | Error failure) {
            if (failure instanceof KvCapacityException) throw failure;   // the refused pass or step changed nothing; earlier passes or steps of this call stay in KV
            try {
                if (isolatedFailure(failure)) {
                    for (var q : inputs) q.close();
                } else {
                    close();
                }
            } catch (RuntimeException | Error closing) {
                failure.addSuppressed(closing);
            }
            throw failure;
        }
    }

    private void ingestGroup(List<PendingQuestion> pack) {
        List<MetalGraph.Input> inputs = new ArrayList<>(pack.size());
        for (var q : pack) inputs.add(new MetalGraph.Input(q.staged, q.ids, 0, q.ids.length - 1));
        // Each participating request has fewer than 512 rows. Adding rows across callers must never
        // authorize a precision change that their individual projections would not have selected.
        graph.append(inputs, new int[0], false);
        if (collecting) observePass(-1);
        for (var q : pack) q.state = QuestionState.INGESTED;
    }

    private static boolean isolatedFailure(Throwable failure) {
        return failure instanceof ComputeException e && (e.code() == ComputeException.Code.RESOURCE_EXHAUSTED
                || e.code() == ComputeException.Code.KERNEL_ERROR);
    }

    private enum QuestionState { NEW, INGESTED, COMPLETE, CANCELLED }

    /** A cancellable private prompt on a specific session. Operate it on the model owner thread. */
    public final class PendingQuestion implements AutoCloseable {
        private final Session session;
        private PagedKvCache.Sequence staged;
        private final int[] ids;
        private QuestionState state = QuestionState.NEW;

        private PendingQuestion(Session session, int[] ids) {
            this.session = session;
            this.ids = ids;
            staged = graph.fork(session.sequence);
        }

        private LlamaModel model() { return LlamaModel.this; }

        /**
         * Evaluate remaining rows, commit this branch, and return its caller-owned full vocabulary. Committing replaces the
         * session's sequence with this branch, which ends the session's admission ({@link Session#admit}).
         */
        public float[] finish() {
            synchronized (LlamaModel.this) {
                requireOpen();
                if (session.pending != this) throw new IllegalStateException("Question is no longer pending");
                try {
                    float[] result;
                    if (state == QuestionState.INGESTED || ids.length == 1) {
                        result = graph.append(staged, ids, ids.length - 1, 1, new int[]{0}, false)[0];
                        if (collecting) observePass(staged.tokens());
                    } else {
                        result = session.appendTo(staged, ids, new int[]{ids.length - 1}, MetalGraph.BATCH)[0];
                    }
                    session.sequence.close();
                    session.sequence = staged;
                    staged = null;
                    session.pending = null;
                    state = QuestionState.COMPLETE;
                    return result;
                } catch (RuntimeException | Error failure) {
                    if (failure instanceof KvCapacityException) throw failure;   // the refused pass or step changed nothing; earlier passes or steps of this call stay in KV
                    try {
                        if (isolatedFailure(failure)) close();
                        else LlamaModel.this.close();
                    } catch (RuntimeException | Error closing) {
                        failure.addSuppressed(closing);
                    }
                    throw failure;
                }
            }
        }

        /** Cancel before or after packed ingestion. The original session retains its committed position. */
        @Override public void close() {
            synchronized (LlamaModel.this) {
                requireOwner(owner);
                if (staged == null) return;
                try { staged.close(); }
                finally {
                    staged = null;
                    session.pending = null;
                    state = QuestionState.CANCELLED;
                }
            }
        }
    }

    private void requireOpen() {
        requireOwner(owner);
        if (closed) throw new IllegalStateException("Model is closed");
    }

    static void requireOwner(Thread owner) {
        if (Thread.currentThread() != owner)
            throw new IllegalStateException("GPU model operations require the thread that opened the model");
    }

    @Override public synchronized void close() {
        requireOwner(owner);
        try {
            if (!closed) {
                closed = true;
                try {
                    for (Session session : List.copyOf(sessions)) session.close();
                } finally {
                    try { graph.close(); }
                    finally { file.close(); }
                }
            }
        } finally {
            // The device retains pending commands after a drain timeout. Its owner can retry close().
            device.close();
        }
    }

    /**
     * How an append of more than 16 tokens is computed (contract v2, C2.2). Appends of at most 16 tokens are computed as
     * decode computes them in either form.
     */
    public enum AppendForm {
        /** Prompt processing: passes of up to 512 rows, the prefill GEMMs and prefill attention. The default. */
        PREFILL,
        /**
         * As decode computes them: passes of at most 16 rows (C2.1 SKINNY and C2.4 attention), so every token's logits and
         * KV equal those of decoding it alone. Slower than prefill for long appends.
         */
        DECODE
    }

    /**
     * One generation stream's host-side sampler over returned logits.
     *
     * @deprecated since 0.2.0: {@link Session#generate} draws on the device (contract v2, C2.7, keyed on the drawn token's
     *     absolute position) and no longer uses this sampler, which doesn't reproduce its tokens and uses the host's
     *     {@code Math.exp}. DynamisMLKernels' {@code Sampler.reference} is the C2.7 twin for sampling returned logits.
     */
    @Deprecated(since = "0.2.0")
    public static final class Sampler {
        private final double temperature;
        private final SplittableRandom rng;
        public Sampler(double temperature, long seed) {
            if (!Double.isFinite(temperature) || temperature < 0) throw new IllegalArgumentException("Invalid temperature");
            this.temperature=temperature;
            this.rng=new SplittableRandom(seed);
        }
        /** Select the next token from one complete vocabulary row. */
        public int next(float[] logits) {
            if (logits.length!=MetalGraph.VOCAB) throw new IllegalArgumentException("Expected the full vocabulary");
            return sample(logits,temperature,rng);
        }
    }

    /** Single-owner KV sequence. GPU operations stay on the thread that opened the resident model. */
    public final class Session implements AutoCloseable {
        private PagedKvCache.Sequence sequence;
        private final PrefillPrecision precision;
        private PendingQuestion pending;
        private GenerationTiming lastGeneration;
        private Speculation.Stats lastSpeculation;
        private final long seed;
        private int forks;
        /** Phase 3·O: the last generate()'s summary and receipt inputs (null unless metrics were collected for it). */
        private RequestMetrics lastRequest;
        private RequestRecord lastRecord;
        private Receipt lastReceipt;

        private Session(PagedKvCache.Sequence sequence, PrefillPrecision precision, long seed) {
            this.sequence = sequence;
            this.precision = precision;
            this.seed = seed;
        }

        /**
         * Admission (Phase 2b): reserves the KV pages for {@code tokens} more positions of this session without running
         * anything, so the later appends up to that length can't run out of KV. Growth happens here if needed. Throws
         * {@link KvCapacityException}, with nothing changed, when the pages don't fit under the model's KV ceiling.
         * <p>The reservation lasts until one of these calls ends it: {@link #truncate} releases the reserved pages after
         * the retained prefix; a question's {@link PendingQuestion#finish()} releases them (the question's branch gets no
         * reserved pages, and its own rows take free pages); {@link #close()} releases them. After such a call, admit again
         * if the guarantee is still needed. Without it, a later pass that needs a page throws {@link KvCapacityException}
         * when the pool is full; it never writes or reads a page that the session no longer holds.
         */
        public void admit(int tokens) {
            synchronized (LlamaModel.this) {
                usable();
                if (tokens < 0 || tokens > (long) capacity - sequence.tokens())
                    throw new IllegalArgumentException("Admission exceeds the remaining context: " + tokens);
                if (!collecting) {
                    graph.admit(sequence, tokens);
                    return;
                }
                // Phase 3·O: the pages it took, from the pool's host-side counters before and after
                int before = graph.kvUsage().usedPages();
                try {
                    graph.admit(sequence, tokens);
                } catch (KvCapacityException refused) {
                    var kv = graph.kvUsage();
                    recorder.admission(tokens, 0, kv.usedPages(), kv.poolPages(), true);
                    throw refused;
                }
                var kv = graph.kvUsage();
                recorder.admission(tokens, kv.usedPages() - before, kv.usedPages(), kv.poolPages(), false);
                observeGrowths();
            }
        }

        /** This session's default seed: {@link #generate(int[], int, double)} draws with it. */
        public long seed() { return seed; }

        /**
         * Fork the committed prefix. The cache copies a shared partial page on its first write. The fork's default seed
         * is derived from this session's and the fork's number ({@link LlamaModel#forkSeed}), so forks that don't pass a
         * seed draw differently, and replaying the same forks in the same order reproduces them.
         */
        public Session fork(PrefillPrecision precision) {
            synchronized (LlamaModel.this) {
                usable();
                checkPrecision(precision);
                return register(graph.fork(sequence), precision, forkSeed(seed, ++forks));
            }
        }

        /** Prepare one private question. Close its handle to cancel, or finish it to commit. */
        public PendingQuestion question(int[] input) {
            synchronized (LlamaModel.this) {
                usable();
                int[] ids = input.clone();
                checkRequest(ids, new int[0], capacity - sequence.tokens());
                pending = new PendingQuestion(this, ids);
                return pending;
            }
        }
        private void requireLive() {
            requireOpen();
            if (!sessions.contains(this)) throw new IllegalStateException("Session is closed");
        }
        private void usable() {
            requireLive();
            if (pending != null) throw new IllegalStateException("Finish or cancel the pending question first");
        }
        /** Timing of this session's last completed {@link #generate}, or null before the first. */
        public GenerationTiming lastGeneration() { synchronized (LlamaModel.this) { requireLive(); return lastGeneration; } }

        /**
         * Phase 3·O: the summary of this session's last {@link #generate} ({@link RequestMetrics}), or null if metrics weren't
         * collected for it ({@link LlamaModel#collectMetrics}).
         */
        public RequestMetrics lastRequest() { synchronized (LlamaModel.this) { requireLive(); return lastRequest; } }

        /**
         * Phase 3·O: the reproducibility receipt of this session's last {@link #generate} ({@link Receipt}), or null if
         * metrics weren't collected for it. Built on the first call; the first receipt of a model computes the model's
         * digest ({@link LlamaModel#modelDigest()}: reads the whole file once).
         */
        public Receipt lastReceipt() {
            synchronized (LlamaModel.this) {
                requireLive();
                if (lastRecord == null) return null;
                if (lastReceipt == null) lastReceipt = receipt(lastRecord, precision);
                return lastReceipt;
            }
        }

        /** Committed position; staged private rows become visible when their question finishes. */
        public int position() { synchronized (LlamaModel.this) { requireLive(); return sequence.tokens(); } }

        /**
         * Discard tokens after retainedTokens and keep the existing prefix in GPU memory. Releases every KV page after the
         * retained prefix, pages reserved by {@link #admit} included.
         */
        public void truncate(int retainedTokens) {
            synchronized (LlamaModel.this) {
                usable();
                if (retainedTokens < 0 || retainedTokens > sequence.tokens())
                    throw new IllegalArgumentException("Invalid retained prefix length");
                graph.truncate(sequence, retainedTokens);
            }
        }

        /** Append a nonempty token sequence and return the last token's complete next-token distribution as logits. */
        public float[] prefill(int[] ids) { return append(ids, ids.length-1)[0]; }

        public float[] decode(int tokenId) { return append(new int[]{tokenId},0)[0]; }

        /**
         * Append IDs and return full logits at the selected zero-based offsets into this input.
         * The offsets must be strictly increasing. An empty selection advances KV without computing the head.
         */
        public float[][] append(int[] input, int... outputOffsets) { return append(input, AppendForm.PREFILL, outputOffsets); }

        /**
         * Append IDs computed in {@code form} and return full logits at the selected zero-based offsets into this input
         * (strictly increasing). {@link AppendForm#DECODE} gives every token the bits decoding it alone would.
         */
        public float[][] append(int[] input, AppendForm form, int... outputOffsets) {
            Objects.requireNonNull(form, "form");
            synchronized (LlamaModel.this) {
                usable();
                int[] ids=input.clone(), rows=outputOffsets.clone();
                checkRequest(ids, rows, capacity-sequence.tokens());
                try {
                    return appendTo(sequence, ids, rows, form == AppendForm.DECODE ? MetalGraph.C24_ROWS : MetalGraph.BATCH);
                } catch (RuntimeException | Error failure) {
                    if (failure instanceof KvCapacityException) throw failure;   // the refused pass or step changed nothing; earlier passes or steps of this call stay in KV
                    // A failed command can leave the GPU or reserved KV pages partially advanced.
                    try {
                        if (sessions.size() > 1 && isolatedFailure(failure)) close();
                        else LlamaModel.this.close();
                    }
                    catch (RuntimeException | Error closing) { failure.addSuppressed(closing); }
                    throw failure;
                }
            }
        }

        private float[][] appendTo(PagedKvCache.Sequence target, int[] ids, int[] rows, int pass) {
            float[][] outputs=new float[rows.length][];
            int next=0;
            for (int offset=0;offset<ids.length;offset+=pass) {
                int count=Math.min(pass,ids.length-offset);
                int first=next;
                while(next<rows.length && rows[next]<offset+count) next++;
                int[] local=new int[next-first];
                for (int j=0;j<local.length;j++) local[j]=rows[first+j]-offset;
                var result=graph.append(target, ids, offset, count, local, precision.reconstructs());
                if (collecting) observePass(target.tokens());
                System.arraycopy(result,0,outputs,first,local.length);
            }
            return outputs;
        }

        /** {@link #generate(int[], int, double, long, int...)} with this session's default seed ({@link #seed()}). */
        public int[] generate(int[] prompt, int maxNewTokens, double temperature) {
            return generate(prompt, maxNewTokens, temperature, seed);
        }

        /**
         * Append the prompt and generate up to maxNewTokens, including a sampled EOS in the returned IDs and KV.
         * Tokens are drawn on the device (contract v2, C2.7): a zero temperature is greedy; a positive one draws by
         * Gumbel-max keyed on (seed, absolute position, token id), so the same prompt, temperature and seed give the same
         * tokens at the same positions. Only each drawn token is read back, not the logits.
         * The checkpoint end-of-text, end-of-message, and end-of-turn tokens always stop, and applications may supply additional stop token IDs.
         */
        public int[] generate(int[] prompt, int maxNewTokens, double temperature, long seed, int... extraStops) {
            return generate(prompt, maxNewTokens, temperature, seed, (LogitBias) null, extraStops);
        }

        /**
         * As {@link #generate(int[], int, double, long, int...)}, with a device logit bias and mask applied at every draw
         * (Phase 2b, contract v2 C2.7; see {@link LogitBias}). Null draws from the logits unchanged. A step whose logits
         * are not finite throws: the bias's bits equal C2.7's order only for finite logits.
         */
        public int[] generate(int[] prompt, int maxNewTokens, double temperature, long seed, LogitBias bias, int... extraStops) {
            synchronized (LlamaModel.this) {
                usable();
                if (maxNewTokens<0 || maxNewTokens>(long)capacity-sequence.tokens()-prompt.length)
                    throw new IllegalArgumentException("Generation exceeds remaining context");
                if (!Double.isFinite(temperature) || temperature < 0) throw new IllegalArgumentException("Invalid temperature");
                var settings = temperature == 0 ? org.dynamisengine.nn.gpu.primitives.Sampler.Settings.greedy()
                        : new org.dynamisengine.nn.gpu.primitives.Sampler.Settings((float) temperature, 0, 1f, seed);
                int[] stops=extraStops.clone();
                for(int token:stops) checkId(token);
                Arrays.sort(stops);
                int[] ids=prompt.clone();
                checkRequest(ids, new int[0], capacity-sequence.tokens());
                long start=System.nanoTime();
                int[] tokens=new int[maxNewTokens];
                long[] selected=new long[maxNewTokens];
                long[] gpu=new long[maxNewTokens];
                var dispatches=new ArrayList<List<DispatchTime>>();
                int count=0;
                // Phase 3·O: this request's metrics hooks, fixed at its start (null when not collecting)
                int startPosition = sequence.tokens();
                var obs = collecting ? new Observation(startPosition + ids.length, settings, bias != null, graph.pipelining()) : null;
                boolean failed = false;
                try {
                    if (maxNewTokens == 0) { appendTo(sequence, ids, new int[0], MetalGraph.BATCH); return tokens; }
                    if (graph.pipelining()) {
                        count = generatePipelined(ids, settings, bias, stops, tokens, selected, gpu, dispatches, obs);
                        return Arrays.copyOf(tokens, count);
                    }
                    int token=draw(ids, settings, bias);
                    noteStep(gpu, dispatches, 0);
                    while (true) {
                        selected[count]=System.nanoTime();
                        tokens[count++]=token;
                        if (obs != null) obs.drew(count - 1, selected, token);
                        boolean stop = isEndOfGeneration(token) || Arrays.binarySearch(stops,token)>=0;
                        if (stop || count==tokens.length) {
                            appendTo(sequence, new int[]{token}, new int[0], MetalGraph.BATCH);   // into KV, no head
                            return Arrays.copyOf(tokens,count);
                        }
                        token=draw(new int[]{token}, settings, bias);
                        noteStep(gpu, dispatches, count);
                    }
                } catch (RuntimeException | Error failure) {
                    failed = true;
                    if (failure instanceof KvCapacityException) throw failure;   // the refused pass or step changed nothing; earlier passes or steps of this call stay in KV
                    // As append: a failed command can leave the GPU or reserved KV pages partially advanced.
                    try {
                        if (sessions.size() > 1 && isolatedFailure(failure)) close();
                        else LlamaModel.this.close();
                    }
                    catch (RuntimeException | Error closing) { failure.addSuppressed(closing); }
                    throw failure;
                } finally {
                    long[] gaps=new long[Math.max(0,count-1)];
                    for (int i=1;i<count;i++) gaps[i-1]=selected[i]-selected[i-1];
                    lastGeneration=new GenerationTiming(count==0 ? -1 : selected[0]-start, gaps, Arrays.copyOf(gpu, count), dispatches);
                    if (obs != null) {
                        obs.finish(startPosition, ids, maxNewTokens, Arrays.copyOf(tokens, count), failed, stops, start, selected, gpu,
                                temperature, seed, bias);
                    } else {
                        lastRequest = null;
                        lastRecord = null;
                        lastReceipt = null;
                    }
                }
            }
        }

        /** Steps the last pipelined generate() submitted before reading the previous token (test hook: the rules drain some). */
        private int aheadSteps;
        int stepsSubmittedAhead() { return aheadSteps; }

        /**
         * Phase 3 decode pipelining (design note 1R; the maintainer's review rules of 2026-12-12 20:20). While step n
         * runs, step n + 1 is already submitted: its first dispatch gathers the token step n drew on the device. The host
         * reads token n afterwards and decides:
         * <ul>
         *   <li>Rule 1, growth: a step that needs a pool growth isn't submitted ahead. The pipeline drains (step n
         *       completes), then the step is submitted the unpipelined way, whose growth sees final KV. The same holds
         *       for any step that takes a page (a new page every 64 tokens, or a shared page's copy): the host writes
         *       its page-table entry, which can't overlap the step in flight (DynamisGPU refuses to map a buffer with
         *       in-flight work). One unpipelined step per page.</li>
         *   <li>Rule 2, limits: no step is submitted beyond maxNewTokens. The last token's KV append runs unpipelined, as
         *       before. Capacity was checked for the whole request up front, so no step passes it either.</li>
         *   <li>Rule 3, stops: when token n stops, step n + 1 is already in flight. It appended token n at its position
         *       with the same layer dispatches as the unpipelined final append, so its KV write stands and its drawn
         *       token and finiteness check are discarded. Length, pages and KV bytes equal the unpipelined run.</li>
         * </ul>
         * Returns the number of tokens written to {@code tokens}; {@code selected}, {@code gpu} and {@code dispatches}
         * as in the unpipelined loop.
         */
        private int generatePipelined(int[] ids, org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings, LogitBias bias,
                                      int[] stops, int[] tokens, long[] selected, long[] gpu, List<List<DispatchTime>> dispatches,
                                      Observation obs) {
            int last=(ids.length-1)/MetalGraph.BATCH*MetalGraph.BATCH;
            if (last>0) appendTo(sequence, Arrays.copyOf(ids,last), new int[0], MetalGraph.BATCH);
            var current = graph.submitDraw(sequence, ids, last, ids.length-last, settings, precision.reconstructs(), bias);
            int count = 0;
            aheadSteps = 0;
            while (true) {
                MetalGraph.Pending next = null;
                try {
                    // the step drawing token count + 1, submitted before token count is read (rules 1 and 2)
                    if (count + 1 < tokens.length && !graph.pagePending(sequence)) {
                        next = graph.submitDrawFromDevice(sequence, settings, bias);
                        aheadSteps++;
                    }
                    var completing = current;
                    current = null;   // completeDraw closes it, whether or not it throws
                    int token = graph.completeDraw(completing);
                    noteStep(gpu, dispatches, count);
                    selected[count] = System.nanoTime();
                    tokens[count++] = token;
                    if (obs != null) obs.drew(count - 1, selected, token);
                    boolean stop = isEndOfGeneration(token) || Arrays.binarySearch(stops, token) >= 0;
                    if (stop || count == tokens.length) {
                        if (next != null) {   // rule 3: its KV write is the stop token's append
                            var discarded = next;
                            next = null;
                            graph.discard(discarded);
                            if (obs != null) obs.discarded();
                        } else {
                            appendTo(sequence, new int[]{token}, new int[0], MetalGraph.BATCH);   // into KV, no head
                        }
                        return count;
                    }
                    // rule 1: no step went ahead because it takes a page (maybe a growth); step count is complete, so take it now
                    current = next != null ? next : graph.submitDraw(sequence, new int[]{token}, 0, 1, settings, precision.reconstructs(), bias);
                    next = null;
                } catch (RuntimeException | Error failure) {
                    // a step still in flight completes before the failure propagates (and the session is closed)
                    for (var pending : new MetalGraph.Pending[] {current, next}) {
                        if (pending == null) continue;
                        try { graph.discard(pending); } catch (RuntimeException | Error ignored) { failure.addSuppressed(ignored); }
                    }
                    throw failure;
                }
            }
        }

        /**
         * Phase 3·O: one generate()'s metrics hooks, created only while collecting. Each reads what the loop already has
         * after a token is read back: the drawing step's {@link StepTiming} ({@link MetalGraph#lastStep()}) and the token
         * times in {@code selected}; it takes no timestamps and submits nothing.
         */
        private final class Observation {
            /** Keys the step drawing token 0 attends: the session's position after the prompt. */
            private final int firstKeys;
            private final org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings;
            private final boolean biased, pipelined;
            private int slow;

            Observation(int firstKeys, org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings, boolean biased, boolean pipelined) {
                this.firstKeys = firstKeys;
                this.settings = settings;
                this.biased = biased;
                this.pipelined = pipelined;
            }

            /**
             * Token i was read back at {@code selected[i]}. Its step is the prompt's last pass for i = 0; for i >= 1 the step
             * that appended token i - 1, whose wall time is the time since token i - 1 was read back.
             */
            void drew(int i, long[] selected, int token) {
                var step = graph.lastStep();
                int keys = firstKeys + i;
                if (i == 0) recorder.promptPass(step.rows(), step.outputRows(), keys, step.wallNs(), step.gpuNs());
                else if (recorder.decodeStep(true, keys, selected[i] - selected[i - 1], step.gpuNs())) slow++;
                recorder.draw(keys, token, settings, biased);
                observeGrowths();
            }

            void discarded() { recorder.discarded(); }

            /** Summarizes the request and keeps its receipt's inputs (built on {@link #lastReceipt()}). */
            void finish(int startPosition, int[] prompt, int maxNewTokens, int[] output, boolean failed, int[] stops, long start,
                        long[] selected, long[] gpu, double temperature, long seed, LogitBias bias) {
                int n = output.length;
                FinishReason reason = failed ? FinishReason.FAILED
                        : n == 0 ? FinishReason.LENGTH
                        : isEndOfGeneration(output[n - 1]) ? FinishReason.END_TOKEN
                        : Arrays.binarySearch(stops, output[n - 1]) >= 0 ? FinishReason.STOP_TOKEN
                        : FinishReason.LENGTH;
                lastRequest = recorder.request(startPosition, prompt.length, n, reason, pipelined, start, selected, gpu, slow);
                lastRecord = new RequestRecord(startPosition, prompt, maxNewTokens, output, reason, temperature, seed, settings, stops,
                        bias, pipelined, graph.routes());
                lastReceipt = null;
                observeGrowths();
            }
        }

        /** Records the GPU time (and, while profiling, the dispatch times) of the step that drew token i. */
        private void noteStep(long[] gpu, List<List<DispatchTime>> dispatches, int i) {
            var step = graph.lastStep();
            gpu[i] = step.gpuNs();
            if (!step.dispatches().isEmpty()) dispatches.add(step.dispatches());
        }

        /**
         * As {@link #generate(int[], int, double, long, int...)} with prompt-lookup speculation (Phase 4): the same tokens
         * and the same KV, bit for bit, in fewer passes when drafts are accepted. After each drawn token, the drafter
         * proposes up to {@code spec.maxDraft()} tokens from the generation's context (the prompt and the tokens drawn so
         * far); one verify pass of at most 16 rows appends the pending token and the drafts and draws a token after every
         * row, each keyed on its absolute position (C2.7), exactly as plain generation draws there. Drafts are accepted
         * while they equal the draws; the first draw that differs (or the one after the last draft) is the next token, and
         * the rejected drafts' KV is truncated (the pages the session held before the pass, an admission's among them,
         * stay). Stops and the token limit end it where plain generation ends, with the same KV.
         * <p>
         * With no draft, a step is plain generation's one-row decode step, and while the drafter has nothing the steps are
         * pipelined under Phase 3b's rules (see the plain loop). When the drafter finds drafts while a step is already in
         * flight, that step completes as a plain step (it draws the token the first draft guessed), and the drafter looks
         * again before the next step. A verify pass runs with no step in flight. A pass whose pages wouldn't fit under the
         * KV ceiling isn't made: that step runs plain.
         * <p>
         * {@link #lastGeneration()}: {@code stepGpuNs} gives the GPU time of the step that drew each token; the tokens a
         * verify pass drew share it, the first carrying it and the others 0. {@link #lastSpeculation()} reports the verify
         * passes, drafts and acceptances. Off unless called with a Speculation; no logit bias.
         */
        public int[] generate(int[] prompt, int maxNewTokens, double temperature, long seed, Speculation spec, int... extraStops) {
            Objects.requireNonNull(spec, "spec");
            synchronized (LlamaModel.this) {
                usable();
                if (maxNewTokens<0 || maxNewTokens>(long)capacity-sequence.tokens()-prompt.length)
                    throw new IllegalArgumentException("Generation exceeds remaining context");
                if (!Double.isFinite(temperature) || temperature < 0) throw new IllegalArgumentException("Invalid temperature");
                var settings = temperature == 0 ? org.dynamisengine.nn.gpu.primitives.Sampler.Settings.greedy()
                        : new org.dynamisengine.nn.gpu.primitives.Sampler.Settings((float) temperature, 0, 1f, seed);
                int[] stops=extraStops.clone();
                for(int token:stops) checkId(token);
                Arrays.sort(stops);
                int[] ids=prompt.clone();
                checkRequest(ids, new int[0], capacity-sequence.tokens());
                long start=System.nanoTime();
                var state=new Speculating(spec, settings, stops, ids, maxNewTokens);
                try {
                    if (maxNewTokens == 0) { appendTo(sequence, ids, new int[0], MetalGraph.BATCH); return new int[0]; }
                    state.run();
                    return Arrays.copyOf(state.tokens, state.count);
                } catch (RuntimeException | Error failure) {
                    if (failure instanceof KvCapacityException) throw failure;   // refused before any GPU work: nothing changed
                    // As append: a failed command can leave the GPU or reserved KV pages partially advanced.
                    try {
                        if (sessions.size() > 1 && isolatedFailure(failure)) close();
                        else LlamaModel.this.close();
                    }
                    catch (RuntimeException | Error closing) { failure.addSuppressed(closing); }
                    throw failure;
                } finally {
                    lastGeneration=state.timing(start);
                    lastSpeculation=new Speculation.Stats(state.passes, state.drafted, state.accepted);
                }
            }
        }

        /** What this session's last speculative {@link #generate} did, or null before the first. */
        public Speculation.Stats lastSpeculation() { synchronized (LlamaModel.this) { requireLive(); return lastSpeculation; } }

        /** One speculative generate(): the drafter's context, the tokens drawn and their timing, the verify counters. */
        private final class Speculating {
            private final Speculation spec;
            private final org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings;
            private final int[] stops, ids, tokens, context;
            private final long[] selected, gpu;
            private final List<List<DispatchTime>> dispatches = new ArrayList<>();
            private int count, known, passes, drafted, accepted;

            Speculating(Speculation spec, org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings, int[] stops, int[] ids, int maxNewTokens) {
                this.spec = spec;
                this.settings = settings;
                this.stops = stops;
                this.ids = ids;
                tokens = new int[maxNewTokens];
                selected = new long[maxNewTokens];
                gpu = new long[maxNewTokens];
                context = Arrays.copyOf(ids, ids.length + maxNewTokens);   // the drafter's view: the prompt, then the drawn tokens
                known = ids.length;
            }

            GenerationTiming timing(long start) {
                long[] gaps=new long[Math.max(0,count-1)];
                for (int i=1;i<count;i++) gaps[i-1]=selected[i]-selected[i-1];
                return new GenerationTiming(count==0 ? -1 : selected[0]-start, gaps, Arrays.copyOf(gpu, count), dispatches);
            }

            /** Records a drawn token; true when generation ends at it (an end-of-generation or stop token, or the limit). */
            private boolean emit(int token) {
                selected[count]=System.nanoTime();
                tokens[count++]=token;
                context[known++]=token;
                return isEndOfGeneration(token) || Arrays.binarySearch(stops,token)>=0 || count==tokens.length;
            }

            /**
             * The drafts after the tokens drawn so far: never past the tokens still to draw or the context, and none when
             * the verify pass's pages wouldn't fit under the KV ceiling (that step runs plain, as plain generation's would).
             */
            private int[] drafts() {
                int limit=Math.min(tokens.length-count-1, capacity-sequence.tokens()-1);
                int[] drafts=spec.propose(context, known, Math.min(limit, spec.maxDraft()));
                return drafts.length == 0 || graph.fits(sequence, 1 + drafts.length) ? drafts : new int[0];
            }

            void run() {
                boolean pipelined = graph.pipelining(), reconstruct = precision.reconstructs();
                MetalGraph.Pending current = null, next = null;
                int token = -1;
                aheadSteps = 0;
                try {
                    if (pipelined) {
                        int last=(ids.length-1)/MetalGraph.BATCH*MetalGraph.BATCH;
                        if (last>0) appendTo(sequence, Arrays.copyOf(ids,last), new int[0], MetalGraph.BATCH);
                        current = graph.submitDraw(sequence, ids, last, ids.length-last, settings, reconstruct, null);
                    } else {
                        token = draw(ids, settings, null);
                        noteStep(gpu, dispatches, 0);
                    }
                    boolean ahead = true;   // the drafter had nothing at the last token: a one-row step may go ahead
                    while (true) {
                        if (current != null) {
                            // a one-row step draws the next token; the one after goes ahead under rules 1 and 2
                            if (ahead && count + 1 < tokens.length && !graph.pagePending(sequence)) {
                                next = graph.submitDrawFromDevice(sequence, settings, null);
                                aheadSteps++;
                            }
                            var completing = current;
                            current = null;   // completeDraw closes it, whether or not it throws
                            token = graph.completeDraw(completing);
                            noteStep(gpu, dispatches, count);
                        }
                        if (emit(token)) {
                            if (next != null) {   // rule 3: its KV write is the stop token's append
                                var discarded = next;
                                next = null;
                                graph.discard(discarded);
                            } else {
                                appendTo(sequence, new int[]{token}, new int[0], MetalGraph.BATCH);   // into KV, no head
                            }
                            return;
                        }
                        int[] drafts = drafts();
                        ahead = drafts.length == 0;
                        if (next != null) {
                            // the step in flight appends token and draws the token the first draft guesses: it completes
                            // as a plain step, nothing goes ahead of it while there are drafts, and the drafter looks again
                            current = next;
                            next = null;
                        } else if (drafts.length > 0) {
                            token = verify(token, drafts);
                            if (token < 0) return;   // an accepted draft ended the generation
                        } else if (pipelined) {
                            // after a verify pass or a drain (rule 1): the input comes from the host, as plain generation's
                            current = graph.submitDraw(sequence, new int[]{token}, 0, 1, settings, reconstruct, null);
                        } else {
                            token = draw(new int[]{token}, settings, null);
                            noteStep(gpu, dispatches, count);
                        }
                    }
                } catch (RuntimeException | Error failure) {
                    // a step still in flight completes before the failure propagates (and the session is closed)
                    for (var pending : new MetalGraph.Pending[] {current, next}) {
                        if (pending == null) continue;
                        try { graph.discard(pending); } catch (RuntimeException | Error ignored) { failure.addSuppressed(ignored); }
                    }
                    throw failure;
                }
            }

            /**
             * One verify pass, with no step in flight: appends {@code token} (drawn, not yet in KV) and {@code drafts}, and
             * draws after every row. Records the accepted drafts and returns the next token (drawn, not yet in KV or
             * recorded), or -1 when an accepted draft ended the generation.
             */
            private int verify(int token, int[] drafts) {
                int base=sequence.tokens(), pages=sequence.pages().length;
                int[] pass=new int[1+drafts.length];
                pass[0]=token;
                System.arraycopy(drafts, 0, pass, 1, drafts.length);
                int[] drawn=graph.appendAndDrawRows(sequence, pass, 0, pass.length, settings, precision.reconstructs());
                noteStep(gpu, dispatches, count);   // the pass's GPU time goes to the first token it drew
                passes++;
                drafted+=drafts.length;
                int a=0;
                while (a<drafts.length && drawn[a]==drafts[a]) a++;
                accepted+=a;
                // accepted drafts are the draws at their positions: record them, stopping where plain generation would
                for (int k=0;k<a;k++) {
                    if (emit(drafts[k])) {
                        graph.rollback(sequence, base+1+k+1, pages);   // token and drafts 0..k stay in KV, as plain generation leaves them
                        return -1;
                    }
                }
                graph.rollback(sequence, base+1+a, pages);   // drop the rejected drafts' KV
                return drawn[a];
            }
        }

        /** Appends ids (prefill form) and draws the next token on the device from the last one's logits. */
        private int draw(int[] ids, org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings, LogitBias bias) {
            int last=(ids.length-1)/MetalGraph.BATCH*MetalGraph.BATCH;
            if (last>0) appendTo(sequence, Arrays.copyOf(ids,last), new int[0], MetalGraph.BATCH);
            return graph.appendAndDraw(sequence, ids, last, ids.length-last, settings, precision.reconstructs(), bias);
        }

        @Override public void close() {
            synchronized (LlamaModel.this) {
                requireOwner(owner);
                if (!sessions.remove(this)) return;
                try { if (pending != null) pending.close(); } finally { sequence.close(); }
            }
        }
    }

    static void checkRequest(int[] ids,int[] rows,int remaining) {
        if (ids.length==0 || ids.length>remaining) throw new IllegalArgumentException("Invalid token count for this session");
        for (int id:ids) checkId(id);
        int previous=-1;
        for (int row:rows) {
            if(row<=previous || row>=ids.length) throw new IllegalArgumentException("Invalid output row "+row);
            previous=row;
        }
    }
    /** Native end-of-text, end-of-message and end-of-turn for the metadata-validated checkpoint vocabulary. */
    public static boolean isEndOfGeneration(int tokenId) {
        return tokenId==128001 || tokenId==128008 || tokenId==128009;
    }

    private static void checkId(int id) {
        if(id<0 || id>=MetalGraph.VOCAB) throw new IllegalArgumentException("Invalid token ID "+id);
    }
    static int sample(float[] logits,double temperature,SplittableRandom rng) {
        int best=0;
        for(int i=0;i<logits.length;i++) {
            if (!Float.isFinite(logits[i])) throw new IllegalArgumentException("Nonfinite logit at row "+i);
            if(logits[i]>logits[best]) best=i;
        }
        if(temperature==0) return best;
        double sum=0;
        for(float value:logits) sum+=Math.exp(((double)value-logits[best])/temperature);
        double threshold=rng.nextDouble()*sum;
        double cumulative=0;
        for(int i=0;i<logits.length;i++) {
            cumulative+=Math.exp(((double)logits[i]-logits[best])/temperature);
            if(threshold<cumulative) return i;
        }
        return best;
    }
}
