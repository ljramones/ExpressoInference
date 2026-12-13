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
     */
    public record GenerationTiming(long timeToFirstTokenNs, long[] interTokenNs) {
        public GenerationTiming { interTokenNs = interTokenNs.clone(); }
        @Override public long[] interTokenNs() { return interTokenNs.clone(); }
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
            if (failure instanceof KvCapacityException) throw failure;   // refused before any GPU work: nothing changed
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

        /** Evaluate remaining rows, commit this branch, and return its caller-owned full vocabulary. */
        public float[] finish() {
            synchronized (LlamaModel.this) {
                requireOpen();
                if (session.pending != this) throw new IllegalStateException("Question is no longer pending");
                try {
                    float[] result;
                    if (state == QuestionState.INGESTED || ids.length == 1) {
                        result = graph.append(staged, ids, ids.length - 1, 1, new int[]{0}, false)[0];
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
                    if (failure instanceof KvCapacityException) throw failure;   // refused before any GPU work: nothing changed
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

        private Session(PagedKvCache.Sequence sequence, PrefillPrecision precision, long seed) {
            this.sequence = sequence;
            this.precision = precision;
            this.seed = seed;
        }

        /**
         * Admission (Phase 2b): reserves the KV pages for {@code tokens} more positions of this session without running
         * anything, so the later appends up to that length can't run out of KV. Growth happens here if needed. Throws
         * {@link KvCapacityException}, with nothing changed, when the pages don't fit under the model's KV ceiling.
         */
        public void admit(int tokens) {
            synchronized (LlamaModel.this) {
                usable();
                if (tokens < 0 || tokens > (long) capacity - sequence.tokens())
                    throw new IllegalArgumentException("Admission exceeds the remaining context: " + tokens);
                graph.admit(sequence, tokens);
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

        /** Committed position; staged private rows become visible when their question finishes. */
        public int position() { synchronized (LlamaModel.this) { requireLive(); return sequence.tokens(); } }

        /** Discard tokens after retainedTokens and keep the existing prefix in GPU memory. */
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
                    if (failure instanceof KvCapacityException) throw failure;   // refused before any GPU work: nothing changed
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
                int count=0;
                try {
                    if (maxNewTokens == 0) { appendTo(sequence, ids, new int[0], MetalGraph.BATCH); return tokens; }
                    int token=draw(ids, settings, bias);
                    while (true) {
                        selected[count]=System.nanoTime();
                        tokens[count++]=token;
                        boolean stop = isEndOfGeneration(token) || Arrays.binarySearch(stops,token)>=0;
                        if (stop || count==tokens.length) {
                            appendTo(sequence, new int[]{token}, new int[0], MetalGraph.BATCH);   // into KV, no head
                            return Arrays.copyOf(tokens,count);
                        }
                        token=draw(new int[]{token}, settings, bias);
                    }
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
                    long[] gaps=new long[Math.max(0,count-1)];
                    for (int i=1;i<count;i++) gaps[i-1]=selected[i]-selected[i-1];
                    lastGeneration=new GenerationTiming(count==0 ? -1 : selected[0]-start, gaps);
                }
            }
        }

        /**
         * As {@link #generate(int[], int, double, long, int...)} with prompt-lookup speculation (Phase 4): the same tokens
         * and the same KV, bit for bit, in fewer passes when drafts are accepted. After each drawn token, the drafter
         * proposes up to {@code spec.maxDraft()} tokens from the generation's context (the prompt and the tokens drawn so
         * far); one verify pass of at most 16 rows appends the pending token and the drafts and draws a token after every
         * row, each keyed on its absolute position (C2.7), exactly as plain generation draws there. Drafts are accepted
         * while they equal the draws; the first draw that differs (or the one after the last draft) is the next token, and
         * the rejected drafts' KV is truncated. With no draft, a step is a plain decode step. {@link #lastSpeculation()}
         * reports the passes, drafts and acceptances.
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
                int[] tokens=new int[maxNewTokens];
                long[] selected=new long[maxNewTokens];
                int[] context=Arrays.copyOf(ids, ids.length+maxNewTokens);   // the drafter's view: prompt, then drawn tokens
                int known=ids.length, passes=0, drafted=0, accepted=0;
                int count=0;
                try {
                    if (maxNewTokens == 0) { appendTo(sequence, ids, new int[0], MetalGraph.BATCH); return tokens; }
                    int pending=draw(ids, settings, null);   // drawn, not yet in KV
                    while (true) {
                        selected[count]=System.nanoTime();
                        tokens[count++]=pending;
                        context[known++]=pending;
                        if (isEndOfGeneration(pending) || Arrays.binarySearch(stops,pending)>=0 || count==tokens.length) {
                            appendTo(sequence, new int[]{pending}, new int[0], MetalGraph.BATCH);   // into KV, no head
                            return Arrays.copyOf(tokens,count);
                        }
                        // drafts never run past the tokens still to draw or the context
                        int limit=Math.min(tokens.length-count-1, capacity-sequence.tokens()-1);
                        int[] drafts=spec.propose(context, known, Math.min(limit, spec.maxDraft()));
                        if (drafts.length == 0) { pending=draw(new int[]{pending}, settings, null); continue; }
                        int base=sequence.tokens();
                        int[] pass=new int[1+drafts.length];
                        pass[0]=pending;
                        System.arraycopy(drafts, 0, pass, 1, drafts.length);
                        int[] drawn=graph.appendAndDrawRows(sequence, pass, 0, pass.length, settings, precision.reconstructs());
                        passes++;
                        drafted+=drafts.length;
                        int a=0;
                        while (a<drafts.length && drawn[a]==drafts[a]) a++;
                        accepted+=a;
                        // accepted drafts are the draws at their positions: emit them, stopping where plain generation would
                        for (int k=0;k<a;k++) {
                            selected[count]=System.nanoTime();
                            tokens[count++]=drafts[k];
                            context[known++]=drafts[k];
                            if (isEndOfGeneration(drafts[k]) || Arrays.binarySearch(stops,drafts[k])>=0 || count==tokens.length) {
                                graph.truncate(sequence, base+1+k+1);   // pending and drafts 0..k stay in KV, as plain generation leaves them
                                return Arrays.copyOf(tokens,count);
                            }
                        }
                        graph.truncate(sequence, base+1+a);   // drop the rejected drafts' KV
                        pending=drawn[a];
                    }
                } catch (RuntimeException | Error failure) {
                    if (failure instanceof KvCapacityException) throw failure;   // refused before any GPU work: nothing changed
                    try {
                        if (sessions.size() > 1 && isolatedFailure(failure)) close();
                        else LlamaModel.this.close();
                    }
                    catch (RuntimeException | Error closing) { failure.addSuppressed(closing); }
                    throw failure;
                } finally {
                    long[] gaps=new long[Math.max(0,count-1)];
                    for (int i=1;i<count;i++) gaps[i-1]=selected[i]-selected[i-1];
                    lastGeneration=new GenerationTiming(count==0 ? -1 : selected[0]-start, gaps);
                    lastSpeculation=new Speculation.Stats(passes, drafted, accepted);
                }
            }
        }

        /** What this session's last speculative {@link #generate} did, or null before the first. */
        public Speculation.Stats lastSpeculation() { synchronized (LlamaModel.this) { requireLive(); return lastSpeculation; } }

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
