package org.dynamisengine.nn.inference.llama31metal;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.kernels.Cast;
import org.dynamisengine.nn.gpu.primitives.*;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Epilogue;

/** A synchronous, checked Llama 3.1 8B GGUF inference session for the public single-sequence Metal adapter. */
final class MetalGraph implements AutoCloseable {
    static final int D = 4096, H = 32, KV = 8, HD = 128, KD = KV * HD, F = 14336, VOCAB = 128256;
    private static final int PAGE = 64;
    static final int BATCH = 512;
    private static final GemmF16.Shape FFN_DECODE = GemmF16.Shape.ofTransposedB(1, F, D, 1, 0);
    private static final Duration TIMEOUT = Duration.ofMinutes(4);
    /**
     * Contract v2's C2.4 decode attention ({@link DecodeAttention}) runs every pass of at most {@value #C24_ROWS} rows by
     * default (Phase 2a W5). {@code -Dexpresso.attention=c24} requires it (failing where the device lacks it);
     * {@code f16} keeps {@link AttentionF16}, the 0.1.x kernel. The default falls back to AttentionF16 where the device
     * lacks C2.4 ({@link #attentionMode()} says which runs).
     */
    static final String ATTENTION_PROPERTY = "expresso.attention";
    /**
     * Contract v2's C2.5 default-mode prefill attention ({@link PrefillAttention}, MLX's kernel adapted) runs prefill-form
     * segments of more than {@value #C25_ABOVE_ROWS} rows by default (Phase 2a W5). {@code -Dexpresso.prefill=c25}
     * requires it; {@code f16} keeps {@link AttentionF16}. The default falls back to AttentionF16 where the device lacks
     * C2.5 ({@link #prefillMode()}).
     */
    static final String PREFILL_PROPERTY = "expresso.prefill";
    static final int C24_ROWS = 16;
    /**
     * C2.5 takes prefill-form segments of more than this many rows; segments of 17 to 48 rows keep AttentionF16, the second
     * prefill kernel (Larry's W3 short-append decision, 2026-12-10: measured crossover, 48 rows C2.5 1.15x slower, 49 rows
     * 0.70x, over 8K and 32K keys). The switch keys on each segment's own row count, never a packed pass's total.
     */
    static final int C25_ABOVE_ROWS = 48;
    /**
     * Under FP16 reconstruction (the default prefill precision since 0.2.0, decision D7), prefill-form passes of more than this many rows reconstruct each eligible layer
     * weight to FP16 and run the dense GEMM (Larry's decision D6, 2026-12-11: C2.2's default tier, 17-512 rows; it was
     * 512-row passes only). Passes of at most 16 rows stay on SKINNY (C2.1), and the packed precision keeps TILED.
     */
    static final int RECONSTRUCT_ABOVE_ROWS = 16;
    /**
     * Error-report slots per layer of a single-row step: two RoPE dispatches and the KV write (folded: one per folded
     * projection, at most three; the fallback: one).
     */
    private static final int ERROR_SLOTS_PER_LAYER = 3;
    /**
     * Phase 3 (the maintainer, 2026-12-14): RoPE and the KV write of single-row, single-sequence steps.
     * {@code -Dexpresso.foldRopeKv=false} (the default): the separate {@code rope}, {@code rope} and {@code kv.write}
     * dispatches. {@code true}: folded into the q|k|v projections' epilogues (DynamisMLKernels'
     * {@link QuantizedGemm#encodeRopeKv}: the stacked q|k|v with {@value #FUSED_QKV_PROPERTY}=true, else q, k and v each),
     * where every projection of the layer folds: the library's preconditions (native Metal with 32-wide SIMD groups, its
     * shapes and alignment; {@code -Ddynamismlkernels.fold=false} turns it off) decide, and where any fails the layer runs
     * the separate GEMV, rope and kv.write sequence (the routing rule, 2026-12-14). Layers on the single-row q|k|v kernel
     * or the norm prologue keep the separate dispatches too. {@code fallback}: one {@link RopeKv} dispatch after the projections instead of the three. Bit for
     * bit the separate dispatches either way (FoldRopeKvHardwareTest).
     */
    static final String FOLD_ROPE_KV_PROPERTY = "expresso.foldRopeKv";
    private enum Fold { OFF, FOLD, FALLBACK }
    private final Fold foldMode = foldMode();
    private static final RopeKv.Rows QKV_ROWS = new RopeKv.Rows(D, KD, KD), Q_ROWS = new RopeKv.Rows(D, 0, 0),
            K_ROWS = new RopeKv.Rows(0, KD, 0), V_ROWS = new RopeKv.Rows(0, 0, KD);
    private RopeKv ropeKv;
    /** Layers of the last single-row step whose RoPE and KV write were folded, and that ran the fallback kernel. */
    private int foldedLayers, fallbackLayers;

    private static Fold foldMode() {
        String mode = System.getProperty(FOLD_ROPE_KV_PROPERTY, "false").trim().toLowerCase(java.util.Locale.ROOT);
        return switch (mode) {
            case "false" -> Fold.OFF;
            case "true" -> Fold.FOLD;
            case "fallback" -> Fold.FALLBACK;
            default -> throw new IllegalArgumentException(FOLD_ROPE_KV_PROPERTY + " must be false, true or fallback: " + mode);
        };
    }

    /** Layers of the last single-row step with RoPE and the KV write folded into the projections. */
    int foldedLayers() { return foldedLayers; }
    /** Layers of the last single-row step on the fallback RoPE + KV kernel. */
    int fallbackLayers() { return fallbackLayers; }
    private final GpuDevice device;
    private final Gguf file;
    private final Norms norms;
    private final Rope rope;
    private final Cast cast;
    private final QuantizedGemm quant, headGemm;
    /**
     * Phase 2b multi-row vocab head: passes of 2-{@value #C24_ROWS} output rows read the head once through C2.1 SKINNY,
     * each row in the 1-row head's order (the default profile runs TILED from 14 rows for the wide Q6_K head).
     */
    private final QuantizedGemm headSkinny;
    /** Phase 2b logit bias and masks (C2.7): fl(l + b) before the sampler, after a finiteness check of l. */
    private final org.dynamisengine.gpu.kernels.Elementwise elementwise;
    private final org.dynamisengine.gpu.kernels.Reduce reduce;
    private final GpuBuffer logitBias, biased, finiteScratch, finiteSum;
    private LogitBias loadedBias;
    /**
     * C2.2: every pass of at most {@value #C24_ROWS} rows runs C2.1 SKINNY. The device profile's own crossover runs TILED from
     * 14 rows for wide Q6_K weights (ffn_down), which changes those rows' bits; this pins SKINNY for them.
     */
    private final QuantizedGemm skinny;
    private final AttentionF16 attention;
    private final DecodeAttention decodeAttention;
    private final PrefillAttention prefillAttention;
    private final Sampler sampler;
    private GpuBuffer decodePartials;
    private final PagedKvCache cache;
    private final Rope.Table ropeTable;
    private final List<GpuBuffer> buffers = new ArrayList<>();
    private final Layer[] layers = new Layer[32];
    private final Weight head;
    private final float epsilon;
    private final GpuBuffer freq, finalNorm, logits, token, x0, x1, norm, q, k, v, qr, kr, qkv, heads, attnOutput, tokenOutput, mid, up, gate, positions;
    private long repackNs, uploadNs, rangeNs;
    private final boolean allowReconstruction;
    /** Fast exact mode (contract v2 C2.8): built inside KitOptions' reproducible scope; C2.4 required, no C2.5. */
    private final boolean fastExact;
    private int eligibleProjections;
    private boolean directPrefill;
    private boolean fusedUpGateAvailable = true;
    private GpuBuffer directScratch;
    private Quantize unpack;
    private GemmF16 dense;
    private boolean profileDispatches;
    private LlamaModel.StepTiming lastStep;
    /**
     * Phase 3 decode pipelining (design note 1R, the maintainer's review 2026-12-12 20:20): generate() submits step n + 1
     * before it reads step n's token, and step n + 1's first dispatch gathers the embedding of the token step n drew on
     * the device. The gather dequantizes the packed token_embd exactly as {@code Gguf.embedding} and rounds to FP16 as the
     * host does (checked byte for byte for every token id). On unless {@code -Dexpresso.pipeline=false}.
     */
    private boolean pipelineGenerate = !"false".equals(System.getProperty("expresso.pipeline"));
    /**
     * Test hook for the sampler race (phase3/sampler-race-2026-12-14.md), {@code -Dexpresso.test.retirementWindow=true},
     * read when the graph is created. On: every step's command buffer also signals {@link #stepFence} at its end, and a
     * device-token step (a pipelined step, encoded while the previous one runs) spins on that fence before encoding its
     * draw, reading only the fence's value (no runtime poll, so nothing is retired meanwhile), until the step in flight
     * has signalled. The draw's sampler slot is then chosen inside the window where the step in flight is past its fences
     * but not yet retired. Off (the default): no fence, no signal, no wait, every command buffer as without the hook. On,
     * each command buffer gets one more end-of-buffer signal (no dispatch, no change of order), and tokens and KV are
     * unchanged (C2.7 keys a draw on its logits, settings and position only).
     */
    private final boolean retirementWindow = Boolean.getBoolean("expresso.test.retirementWindow");
    private GpuFence stepFence;   // the hook's end-of-step fence; null when off
    private long stepSignal;      // the value the last submitted step signalled
    private long windowWaits;     // device-token steps that waited for the step in flight to signal
    private Embedding embedding;
    private Embedding.Table embedTable;
    private GpuBuffer embedBuffer;
    private int highWaterPages;
    private final int maxPages;
    private final List<LlamaModel.KvGrowth> growths = new ArrayList<>();

    /**
     * Amendment C: before a pass reserves, grows every layer's pools (DynamisMLKernels' realloc-and-copy, one pool at a
     * time) when the pass needs more pages than are free: to twice the pages, or more if the pass needs it, capped at
     * the capacity. Prior steps are complete (every pass awaits its submission), so the copies see final KV.
     */
    private void growFor(List<Rows> segments) {
        int need = 0;
        for (var segment : segments) need = Math.addExact(need, cache.pagesNeeded(segment.sequence(), segment.count()));
        growFor(need);
    }

    /**
     * Admission (Phase 2b): the pages for {@code tokens} more positions of {@code seq}, without writing KV, growing the
     * pools if needed; {@link KvCapacityException} before any change when they don't fit under the ceiling.
     */
    void admit(PagedKvCache.Sequence seq, int tokens) {
        int need = cache.pagesNeeded(seq, tokens);
        growFor(need);
        cache.admit(seq, tokens);
    }

    private void growFor(int need) {
        var stats = cache.stats();
        int pages = stats.pages(), used = pages - stats.free();
        if (used + need > maxPages) {
            refusals++;
            throw new KvCapacityException(need, maxPages - used, maxPages, PAGE_BYTES);
        }
        if (need <= stats.free()) return;
        int target = Math.min(maxPages, Math.max(2 * pages, used + need));
        if (target <= pages) return;   // at the ceiling: reserve reports the shortage
        var pause = cache.grow(target);
        growths.add(new LlamaModel.KvGrowth(pages, target, pause.toNanos()));
    }

    List<LlamaModel.KvGrowth> growths() { return List.copyOf(growths); }

    /** Phase 3·O: passes and admissions refused for KV ({@link KvCapacityException}) since the model opened. */
    private long refusals;
    long refusals() { return refusals; }
    /** Phase 3·O: the number of KV growths so far, so a metrics hook sees a new one without copying the list. */
    int growthCount() { return growths.size(); }
    LlamaModel.KvGrowth growth(int index) { return growths.get(index); }

    /**
     * Phase 3·O receipt: the engine's own route choices, from the flags and counters it already holds (the fold's layer
     * counts are the last one-row step's). DynamisMLKernels' internal routes are selected by its flags and the device
     * fingerprint, which the receipt records beside these.
     */
    java.util.Map<String, String> routes() {
        var r = new java.util.TreeMap<String, String>();
        r.put("attention.decode", attentionMode());
        r.put("attention.prefill", prefillMode());
        r.put("fusedQkv.layers", Integer.toString(fusedLayers));
        r.put("qkvSingle", qkvSingleMode);
        r.put("qkvSingle.layers", Integer.toString(singleRowQkvLayers()));
        r.put("qkvNorm", Boolean.toString(qkvNorm));
        r.put("packedQkv.supported", Boolean.toString(quant.supportsPackedQkv()));
        r.put("foldRopeKv", foldMode.name().toLowerCase(java.util.Locale.ROOT));
        r.put("foldRopeKv.foldedLayers", Integer.toString(foldedLayers));
        r.put("foldRopeKv.fallbackLayers", Integer.toString(fallbackLayers));
        r.put("fusedUpGate", fusedUpGateAvailable ? "available" : "unsupported");
        r.put("reconstruction.weights", Integer.toString(directWeights()));
        return r;
    }

    /** Set between requests on this single-owner synchronous session. Zero signals exact fallback. */
    public int prefillReconstruction(boolean requested) {
        if (!requested) {
            directPrefill = false;
            return 0;
        }
        if (!allowReconstruction) throw new IllegalStateException("FP16 weight reconstruction was not enabled at load");
        if (eligibleProjections == 0) return 0;
        if (directScratch == null) {
            try {
                directScratch = buffer(2L * F * D);
            } catch (ComputeException failure) {
                if (failure.code() != ComputeException.Code.RESOURCE_EXHAUSTED) throw failure;
                return 0;
            }
            unpack = Quantize.create(device);
            dense = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP16);
        }
        directPrefill = true;
        return eligibleProjections;
    }

    private record Weight(String name, QuantizedMatrix shape, GpuBuffer data, boolean safeHalf) {}

    /**
     * Phase 2a instrument: receives the FP16 input row of every single-row projection the filter selects (GGUF tensor
     * name, k halves), after the step's submission completes. It doesn't change any result. Package-private; for
     * capturing real operands only.
     */
    interface ProjectionCapture {
        boolean wants(String weight);
        void accept(String weight, byte[] fp16Row);
    }
    private ProjectionCapture capture;
    private record Captured(String weight, GpuReadback row) {}
    private final List<Captured> captured = new ArrayList<>();
    void captureProjections(ProjectionCapture capture) { this.capture = capture; }
    private void captureInput(GpuCommandEncoder e, Weight w, GpuBuffer in, int m) {
        if (capture == null || m != 1 || !capture.wants(w.name())) return;
        try (var row = in.slice(0, 2L * w.shape().cols())) { captured.add(new Captured(w.name(), e.download(row))); }
    }
    private record Layer(GpuBuffer n1, GpuBuffer n2, Weight q, Weight k, Weight v, Weight o, Weight up, Weight gate, Weight down, Weight qkv) {}
    long repackNs() { return repackNs; }
    long uploadNs() { return uploadNs; }
    long rangeNs() { return rangeNs; }
    int directWeights() { return directPrefill ? eligibleProjections : 0; }
    void profileDispatches(boolean enabled) { profileDispatches = enabled; }
    LlamaModel.StepTiming lastStep() { return lastStep; }
    LlamaModel.KvUsage kvUsage() {
        var stats = cache.stats();
        return new LlamaModel.KvUsage(PAGE, stats.pages(), stats.pages() - stats.free(), highWaterPages);
    }

    /** Open with an externally owned device; device closure also cleans up a partially loaded model. */
    MetalGraph(GpuDevice device, Gguf file, int capacity, boolean allowReconstruction, boolean fastExact) {
        this(device, file, capacity, capacity, allowReconstruction, fastExact);
    }

    /**
     * {@code capacity} is the most tokens the model may hold (the RoPE table and the KV pools' ceiling); the pools start
     * with pages for {@code initialTokens} and grow geometrically (amendment C, Phase 2b) when a pass needs more pages
     * than are free. {@code initialTokens == capacity} reserves up front, as when the maximum length is known.
     */
    MetalGraph(GpuDevice device, Gguf file, int capacity, int initialTokens, boolean allowReconstruction, boolean fastExact) {
        this(device, file, capacity, initialTokens, Long.MAX_VALUE, allowReconstruction, fastExact);
    }

    /** Bytes of one KV page across every layer: K and V, FP16. */
    static final long PAGE_BYTES = 32L * 2 * KV * PAGE * HD * 2;

    /**
     * As above, with the pools' ceiling in bytes (Phase 2b): growth stops at {@code ceilingBytes / PAGE_BYTES} pages
     * (or the capacity's pages when that is less), and {@link #admit} refuses beyond it with {@link KvCapacityException}.
     */
    MetalGraph(GpuDevice device, Gguf file, int capacity, int initialTokens, long ceilingBytes, boolean allowReconstruction, boolean fastExact) {
        this.device = device;
        this.file = file;
        this.fastExact = fastExact;
        if (fastExact && allowReconstruction) throw new IllegalArgumentException("fast exact mode runs the packed prefill precision (D7)");
        this.allowReconstruction = allowReconstruction;
        if (!file.text("general.architecture").equals("llama") || file.integer("llama.block_count") != layers.length
                || file.integer("llama.embedding_length") != D || file.integer("llama.feed_forward_length") != F
                || file.integer("llama.attention.head_count") != H || file.integer("llama.attention.head_count_kv") != KV
                || file.integer("llama.rope.dimension_count") != HD || capacity < 1 || capacity > file.integer("llama.context_length"))
            throw new IllegalArgumentException("Expected a Llama 3.1 8B checkpoint and a supported context capacity");
        epsilon = (float) file.decimal("llama.attention.layer_norm_rms_epsilon");
        norms = Norms.create(device, Precision.FP16, Precision.FP16);
        rope = Rope.create(device, Precision.FP16, Precision.FP16);
        cast = Cast.create(device);
        quant = QuantizedGemm.createForFixedDispatches(device, GemmF16.Input.FP16, Precision.FP16);
        headGemm = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP32);
        headSkinny = QuantizedGemm.create(device, QuantizedGemm.Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP32);
        elementwise = org.dynamisengine.gpu.kernels.Elementwise.create(device);
        reduce = org.dynamisengine.gpu.kernels.Reduce.create(device);
        skinny = QuantizedGemm.create(device, QuantizedGemm.Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP16);
        attention = AttentionF16.create(device, Precision.FP16);
        decodeAttention = decodeAttention(device, fastExact);
        // fast exact: prefill-form passes run AttentionF16's portable flash (created in the reproducible scope), not C2.5
        prefillAttention = fastExact ? null : prefillAttention(device);
        sampler = Sampler.create(device);
        if (foldMode == Fold.FALLBACK) ropeKv = RopeKv.create(device);
        if (retirementWindow) stepFence = device.fence();
        if (initialTokens < 1 || initialTokens > capacity) throw new IllegalArgumentException("initial tokens outside 1.." + capacity);
        maxPages = ceilingBytes == Long.MAX_VALUE ? Math.ceilDiv(capacity, PAGE) : Math.toIntExact(ceilingBytes / PAGE_BYTES);
        if (maxPages < Math.ceilDiv(initialTokens, PAGE)) throw new IllegalArgumentException("the KV ceiling is below the initial pools");
        cache = PagedKvCache.create(device, new PagedKvCache.Config(layers.length, KV, HD, PAGE, Math.ceilDiv(initialTokens, PAGE)));
        float[] factors = file.floats("rope_freqs.weight");
        if (factors.length != HD / 2) throw new IllegalArgumentException("RoPE factor count");
        double theta = file.decimal("llama.rope.freq_base");
        float[] cs = new float[capacity * HD];
        for (int i=0; i<factors.length; i++) {
            if (!(factors[i]>0 && Float.isFinite(factors[i]))) throw new IllegalArgumentException("Invalid RoPE factor");
            // StrictMath: the same table on every JVM and platform (fast exact's cross-device identity starts here)
            double frequency = StrictMath.pow(theta, -2.0 * i / HD) / factors[i];
            for (int p=0; p<capacity; p++) {
                cs[p*HD+2*i]=(float)StrictMath.cos(p*frequency);
                cs[p*HD+2*i+1]=(float)StrictMath.sin(p*frequency);
            }
        }
        ropeTable = Rope.Table.of(capacity, HD, cs);
        freq = upload(ropeTable.bytes());
        for (int i=0; i<layers.length; i++) {
            String b="blk."+i+".";
            layers[i]=new Layer(vector(b+"attn_norm.weight"), vector(b+"ffn_norm.weight"),
                    weight(b+"attn_q.weight",D,D), weight(b+"attn_k.weight",KD,D), weight(b+"attn_v.weight",KD,D),
                    weight(b+"attn_output.weight",D,D), weight(b+"ffn_up.weight",F,D), weight(b+"ffn_gate.weight",F,D),
                    weight(b+"ffn_down.weight",D,F), fusedQkv(b));
            boolean sameType = file.sameType(b+"attn_q.weight", b+"attn_k.weight", b+"attn_v.weight");
            singleRowQkv[i] = qkvSingle && ("true".equals(qkvSingleMode) || ("q4v".equals(qkvSingleMode) ? sameType : !sameType));
        }
        finalNorm=vector("output_norm.weight");
        head=weight("output.weight",VOCAB,D);
        logits=buffer(4L*VOCAB*C24_ROWS);
        logitBias=buffer(4L*VOCAB); biased=buffer(4L*VOCAB); finiteScratch=buffer(4L*VOCAB); finiteSum=buffer(4L*(FINITE_ROWS+4));
        // one drawn token per row of a verify pass (Phase 4); the device-side gather reads row 0, so it follows one-row draws only
        token=buffer(4L*C24_ROWS);
        positions=buffer(4L*BATCH);
        x0=activation(D); x1=activation(D); norm=activation(D);
        q=activation(D); k=activation(KD); v=activation(KD); qr=activation(D); kr=activation(KD); qkv=buffer(2L*(D+2*KD));
        heads=activation(D); attnOutput=activation(D); tokenOutput=activation(D); mid=activation(D);
        up=activation(F); gate=activation(F);
        if (decodeAttention != null) decodePartials = buffer(decodeAttention.partialsBytes(H, C24_ROWS, HD));
        if (pipelineGenerate) embeddingTable();
        if (!"false".equals(System.getProperty(EAGER_PIPELINES_PROPERTY))) prepareDecodePipelines();
    }

    /**
     * Phase 3, eager pipelines: {@code -Dexpresso.eagerPipelines=false} leaves the decode pipelines to their first use, as
     * before (an arm can compare the two within one jar); on by default. Read when the graph is created.
     */
    static final String EAGER_PIPELINES_PROPERTY = "expresso.eagerPipelines";

    /**
     * Phase 3, eager pipelines: creates at load every pipeline a single-row decode step dispatches, so no decode step
     * compiles one (DynamisMLKernels creates its GEMV and C2.4 pipelines on first use, so a fresh process's first decode
     * step, and the first step of each new C2.4 NSG class, paid for them). It walks {@link #layer} and the vocab head for one
     * row with the step's own buffers, so each kernel picks the route the step takes; nothing is recorded or submitted, and
     * no dispatch, buffer or result changes. The norms, RoPE, the KV write, the fallback RopeKv, the sampler and the
     * embedding gather compile when they are created, above.
     */
    private void prepareDecodePipelines() {
        // the fold's route doesn't depend on the sequence or the position: an empty sequence (no pages) stands in for the step's
        try (var probe = foldMode == Fold.FOLD ? cache.newSequence() : null) {
            for (int i = 0; i < layers.length; i++) {
                Layer b = layers[i];
                GpuBuffer in = i % 2 == 0 ? x0 : x1, out = i % 2 == 0 ? x1 : x0;
                var target = probe == null ? null : new RopeKv.Target(positions, ropeTable, freq, Rope.Layout.INTERLEAVED, qr, cache, i, probe, 0);
                // the q|k|v routes in layer()'s order
                if (qkvNorm && capture == null && quant.supportsPackedQkv()) {
                    quant.preparePackedQkvNorm(b.q.shape, b.k.shape, b.v.shape);
                } else if (singleRowQkv[i] && quant.supportsPackedQkv()) {
                    quant.preparePackedQkv(b.q.shape, b.k.shape, b.v.shape);
                } else if (target != null && !singleRowQkv[i] && folds(b, target)) {
                    if (b.qkv != null) {
                        quant.prepareRopeKv(norm, b.qkv.shape, b.qkv.data, QKV_ROWS, target);
                    } else {
                        quant.prepareRopeKv(norm, b.q.shape, b.q.data, Q_ROWS, target);
                        quant.prepareRopeKv(norm, b.k.shape, b.k.data, K_ROWS, target);
                        quant.prepareRopeKv(norm, b.v.shape, b.v.data, V_ROWS, target);
                    }
                } else if (b.qkv != null) {
                    prepareProjection(norm, b.qkv, qkv, Epilogue.NONE, null);
                } else {
                    prepareProjection(norm, b.q, q, Epilogue.NONE, null);
                    prepareProjection(norm, b.k, k, Epilogue.NONE, null);
                    prepareProjection(norm, b.v, v, Epilogue.NONE, null);
                }
                prepareProjection(tokenOutput, b.o, mid, Epilogue.NONE.withResidual(), in);
                // tryFusedUpGate's route; where it refuses (UNSUPPORTED), the separate up and gate
                if (!fusedUpGateAvailable || quant.algorithm(FFN_DECODE, b.up.shape) != QuantizedGemm.Algorithm.SKINNY
                        || !quant.prepareFusedQ4kUpGate()) {
                    prepareProjection(norm, b.up, up, Epilogue.NONE, null);
                    prepareProjection(norm, b.gate, gate, Epilogue.NONE.withActivation(Epilogue.Activation.SILU).withGate(), null);
                }
                prepareProjection(gate, b.down, out, Epilogue.NONE.withResidual(), mid);
            }
        }
        // C2.4: every NSG class a one-row pass can take, so no key count compiles one mid-generation
        if (decodeAttention != null) decodeAttention.prepare(HD, 1);
        prepareProjection(norm, head, logits, Epilogue.NONE, null);   // the head over a draw's one row
    }

    /** Creates the pipeline {@link #project} dispatches for one row of {@code w}. */
    private void prepareProjection(GpuBuffer in, Weight w, GpuBuffer out, Epilogue ep, GpuBuffer residual) {
        var shape = GemmF16.Shape.ofTransposedB(1, w.shape.rows(), w.shape.cols(), 1, 0);
        var gemm = w == head ? headGemm : quant;
        if (w != head && quant.algorithm(shape, w.shape()) != QuantizedGemm.Algorithm.SKINNY) gemm = skinny;
        gemm.prepare(in, w.shape, w.data, out, shape, ep, residual);
    }

    /** C2.4 decode attention unless {@value #ATTENTION_PROPERTY} is f16 (null), or the device lacks it by default. */
    private static DecodeAttention decodeAttention(GpuDevice device, boolean fastExact) {
        String mode = fastExact ? "c24" : System.getProperty(ATTENTION_PROPERTY, "default");   // fast exact requires C2.4
        if (mode.equals("f16")) return null;
        if (!mode.equals("c24") && !mode.equals("default"))
            throw new IllegalArgumentException(ATTENTION_PROPERTY + " must be f16 or c24: " + mode);
        var c24 = DecodeAttention.create(device);
        if (!c24.supported()) {
            c24.close();
            if (mode.equals("default")) return null;
            throw new UnsupportedOperationException("C2.4 decode attention is not supported on " + device.adapter().name());
        }
        return c24;
    }

    /** C2.5 prefill attention unless {@value #PREFILL_PROPERTY} is f16 (null), or the device lacks it by default. */
    private static PrefillAttention prefillAttention(GpuDevice device) {
        String mode = System.getProperty(PREFILL_PROPERTY, "default");
        if (mode.equals("f16")) return null;
        if (!mode.equals("c25") && !mode.equals("default"))
            throw new IllegalArgumentException(PREFILL_PROPERTY + " must be f16 or c25: " + mode);
        var c25 = PrefillAttention.create(device);
        if (!c25.supported()) {
            c25.close();
            if (mode.equals("default")) return null;
            throw new UnsupportedOperationException("C2.5 prefill attention is not supported on " + device.adapter().name());
        }
        return c25;
    }

    /** The prefill attention in use for passes of more than 48 rows (17-48 rows: AttentionF16): "c25" or "f16". */
    String prefillMode() { return prefillAttention != null ? "c25" : fastExact ? "portable" : "f16"; }

    boolean fastExact() { return fastExact; }

    /** The decode attention in use for passes of at most 16 rows: "c24" or "f16". */
    String attentionMode() { return decodeAttention != null ? "c24" : "f16"; }

    private GpuBuffer activation(int width) { return buffer(2L*BATCH*width); }
    private GpuBuffer buffer(long size) {
        var b=device.allocate(new BufferDescriptor(size,EnumSet.of(BufferUsage.STORAGE,BufferUsage.TRANSFER_SOURCE,BufferUsage.TRANSFER_DESTINATION),Placement.PRIVATE));
        buffers.add(b);
        return b;
    }
    private GpuBuffer upload(byte[] bytes) {
        long start = System.nanoTime();
        var b=buffer(bytes.length);
        try (var e=device.encoder()) {
            e.upload(b,bytes);
            try (var s=device.queue().submit(e)) { await(s); }
        }
        uploadNs += System.nanoTime() - start;
        return b;
    }
    private GpuBuffer vector(String name) {
        float[] data=file.floats(name);
        if (data.length!=D) throw new IllegalArgumentException(name+" width");
        var bytes=ByteBuffer.allocate(4*D).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(data);
        return upload(bytes.array());
    }
    private static boolean fusedQkvEnabled() {
        String v = System.getProperty(FUSED_QKV_PROPERTY, "true").trim().toLowerCase(java.util.Locale.ROOT);
        return switch (v) {
            case "true" -> true;
            case "false" -> false;
            default -> throw new IllegalArgumentException(FUSED_QKV_PROPERTY + " must be true or false: " + v);
        };
    }

    /**
     * Phase 3 (on by default since 2026-12-14; {@value #FUSED_QKV_PROPERTY}=false turns it off): q, k
     * and v stacked into one 6,144-row weight, read by one
     * SKINNY dispatch per single-row decode step. Each row keeps its C2.1 order (it depends on k, not on n or on the
     * other rows), so the bits can't change; the test compares them with the unfused path. Layers whose q, k and v differ
     * in format (a Q6_K v) stay unfused. The Phase 3 ladders kept it.
     */
    private Weight fusedQkv(String b) {
        if (!fusedQkvEnabled) return null;
        String q = b + "attn_q.weight", k = b + "attn_k.weight", v = b + "attn_v.weight";
        if (!file.sameType(q, k, v)) return null;
        var packed = file.stacked(q, k, v);
        if (packed.matrix().rows() != D + 2 * KD || packed.matrix().cols() != D) throw new IllegalStateException("stacked q|k|v shape");
        fusedLayers++;
        return new Weight(b + "attn_qkv", packed.matrix(), upload(packed.bytes()), false);
    }

    /**
     * Phase 3: the single-row q|k|v kernel. {@value #QKV_SINGLE_PROPERTY}=true: every layer, both v formats;
     * {@code =q4v}: only the layers whose q, k and v share a format (the prototype's 16), so a ladder can split the
     * kernel's speed (prototype to q4v) from its coverage (q4v to true), as the maintainer asked on 2026-12-13.
     * {@code =q6v}: only the 16 layers with a Q6_K v; with {@value #FUSED_QKV_PROPERTY}=true the other 16 run the fused
     * prototype, the combination ladder B implied (the maintainer, 2026-12-13 19:50).
     */
    static final String QKV_SINGLE_PROPERTY = "expresso.qkvSingle";
    private final String qkvSingleMode = System.getProperty(QKV_SINGLE_PROPERTY, "false");
    private final boolean qkvSingle = "true".equals(qkvSingleMode) || "q4v".equals(qkvSingleMode) || "q6v".equals(qkvSingleMode);
    /** Per layer: whether its single-row decode step uses the single-row q|k|v kernel. */
    private final boolean[] singleRowQkv = new boolean[32];
    /** Layers on the single-row q|k|v kernel (0 unless {@value #QKV_SINGLE_PROPERTY} is set). */
    int singleRowQkvLayers() { int n = 0; for (boolean on : singleRowQkv) if (on) n++; return n; }
    /** Phase 3: the attention norm folded into the single-row q|k|v kernel ({@value #QKV_NORM_PROPERTY}=true). */
    static final String QKV_NORM_PROPERTY = "expresso.qkvNorm";
    private final boolean qkvNorm = Boolean.getBoolean(QKV_NORM_PROPERTY);
    static final String FUSED_QKV_PROPERTY = "expresso.fusedQkv";
    private final boolean fusedQkvEnabled = fusedQkvEnabled();
    private int fusedLayers;
    /** Layers whose q|k|v run as one dispatch (16 by default; 0 with {@value #FUSED_QKV_PROPERTY}=false). */
    int fusedQkvLayers() { return fusedLayers; }

    private Weight weight(String name,int rows,int cols) {
        var desc=file.tensor(name);
        if (desc.rows()!=rows || desc.cols()!=cols) throw new IllegalArgumentException(name+" shape");
        long start = System.nanoTime();
        var packed=file.matrix(name);
        repackNs += System.nanoTime() - start;
        start = System.nanoTime();
        boolean safeHalf = allowReconstruction && !name.equals("output.weight")
                && ReconstructionRange.withinFiniteHalf(packed.matrix(), packed.bytes());
        rangeNs += System.nanoTime() - start;
        if (safeHalf) eligibleProjections++;
        return new Weight(name,packed.matrix(),upload(packed.bytes()),safeHalf);
    }
    private static void await(GpuSubmission s) {
        if (!s.await(TIMEOUT)) throw new IllegalStateException("Metal submission timed out");
    }
    PagedKvCache.Sequence sequence() { return cache.newSequence(); }
    PagedKvCache.Sequence fork(PagedKvCache.Sequence seq) { return cache.fork(seq); }
    void truncate(PagedKvCache.Sequence sequence, int tokens) { cache.truncate(sequence, tokens); }

    private void project(GpuCommandEncoder e, GpuBuffer in, Weight w, GpuBuffer out, int m, Epilogue ep, GpuBuffer g, GpuBuffer residual, boolean reconstruct) {
        var shape=GemmF16.Shape.ofTransposedB(m,w.shape.rows(),w.shape.cols(),1,0);
        captureInput(e, w, in, m);
        if (m > RECONSTRUCT_ABOVE_ROWS && reconstruct && directPrefill && w != head && w.safeHalf()) {
            unpack.unpackF16(e, w.shape(), w.data(), directScratch);
            dense.encode(e, in, directScratch, out, shape, ep, null, g, residual);
            return;
        }
        var gemm = w==head ? (m == 1 ? headGemm : headSkinny) : quant;
        if (m <= C24_ROWS && w != head && quant.algorithm(shape, w.shape()) != QuantizedGemm.Algorithm.SKINNY) gemm = skinny;
        gemm.encode(e,in,w.shape,w.data,out,shape,ep,null,g,residual);
    }
    private record Rows(PagedKvCache.Sequence sequence, int start, int offset, int count) {}

    /**
     * Attention for every segment of the pass: rotated q and k from qr and kr, values from {@code values}; {@code written}:
     * the step's keys and values are already in the cache (the fold or the fallback), so no KV write.
     */
    private void attention(GpuCommandEncoder e, List<Rows> segments, int i, GpuBuffer values, GpuCommandEncoder.ErrorBatch errors, boolean written) {
        for (Rows segment : segments) {
            if (segments.size() == 1) {
                attend(e, i, segment, kr, values, qr, tokenOutput, errors, written);
            } else {
                try (var keyRows = kr.slice(2L * KD * segment.offset(), 2L * KD * segment.count());
                     var valueRows = values.slice(2L * KD * segment.offset(), 2L * KD * segment.count());
                     var queryRows = qr.slice(2L * D * segment.offset(), 2L * D * segment.count());
                     var outputRows = tokenOutput.slice(2L * D * segment.offset(), 2L * D * segment.count())) {
                    attend(e, i, segment, keyRows, valueRows, queryRows, outputRows, errors, false);
                }
            }
        }
    }

    /**
     * Whether every projection of layer {@code b}'s single-row q|k|v folds RoPE and the KV write ({@value #FOLD_ROPE_KV_PROPERTY}
     * =true): the stacked q|k|v where the layer has it, else q, k and v.
     */
    private boolean folds(Layer b, RopeKv.Target target) {
        if (b.qkv != null) return quant.supportsRopeKv(norm, b.qkv.shape, b.qkv.data, QKV_ROWS, target);
        return quant.supportsRopeKv(norm, b.q.shape, b.q.data, Q_ROWS, target) && quant.supportsRopeKv(norm, b.k.shape, b.k.data, K_ROWS, target)
                && quant.supportsRopeKv(norm, b.v.shape, b.v.data, V_ROWS, target);
    }

    private void layer(GpuCommandEncoder e, List<Rows> segments, int i, int m, GpuBuffer in, GpuBuffer out,
            GpuCommandEncoder.ErrorBatch errors, boolean reconstruct) {
        Layer b=layers[i];
        boolean prologue = m == 1 && qkvNorm && capture == null && quant.supportsPackedQkv();
        if (!prologue) norms.encode(e,Norms.Kind.RMS,in,null,null,b.n1,null,norm,Norms.Shape.of(m,D,epsilon));
        GpuBuffer qIn = q, kIn = k, vIn = v;
        GpuBuffer qSlice = null, kSlice = null, vSlice = null;
        // Phase 3: where a single-row, single-sequence step's q go rotated (qr) and its k and v (layer i's pools at the
        // sequence's position), for the fold and the fallback
        RopeKv.Target target = m == 1 && segments.size() == 1 && foldMode != Fold.OFF
                ? new RopeKv.Target(positions, ropeTable, freq, Rope.Layout.INTERLEAVED, qr, cache, i, segments.getFirst().sequence(),
                        segments.getFirst().start())
                : null;
        boolean written = false;   // q rotated into qr and k, v in the cache
        if (prologue) {
            // Phase 3 (design note 3a): the attention norm folded into the single-row q|k|v dispatch; every group
            // recomputes norm_f16_h's result bit for bit, so q, k and v are unchanged
            quant.encodePackedQkvNorm(e, in, b.n1, epsilon, b.q.shape, b.q.data, b.k.shape, b.k.data, b.v.shape, b.v.data, qkv);
            qIn = qSlice = qkv.slice(0, 2L * D);
            kIn = kSlice = qkv.slice(2L * D, 2L * KD);
            vIn = vSlice = qkv.slice(2L * (D + KD), 2L * KD);
        } else if (m == 1 && singleRowQkv[i] && quant.supportsPackedQkv()) {
            // Phase 3 (the maintainer, 2026-12-13): DynamisMLKernels' single-row q|k|v dispatch, every layer (v in Q4_K or
            // Q6_K); each row keeps its SKINNY order (C2.1), so the bits equal the three separate projections
            captureInput(e, b.q, norm, 1);
            captureInput(e, b.k, norm, 1);
            captureInput(e, b.v, norm, 1);
            quant.encodePackedQkv(e, norm, b.q.shape, b.q.data, b.k.shape, b.k.data, b.v.shape, b.v.data, qkv);
            qIn = qSlice = qkv.slice(0, 2L * D);
            kIn = kSlice = qkv.slice(2L * D, 2L * KD);
            vIn = vSlice = qkv.slice(2L * (D + KD), 2L * KD);
        } else if (target != null && foldMode == Fold.FOLD && !singleRowQkv[i] && folds(b, target)) {
            // Phase 3 (the maintainer, 2026-12-14): RoPE and the KV write folded into the projections, bit for bit the
            // separate rope, rope and kv.write
            if (b.qkv != null) {
                captureInput(e, b.qkv, norm, 1);
                quant.encodeRopeKv(e, norm, b.qkv.shape, b.qkv.data, QKV_ROWS, target, errors);
            } else {
                captureInput(e, b.q, norm, 1);
                captureInput(e, b.k, norm, 1);
                captureInput(e, b.v, norm, 1);
                quant.encodeRopeKv(e, norm, b.q.shape, b.q.data, Q_ROWS, target, errors);
                quant.encodeRopeKv(e, norm, b.k.shape, b.k.data, K_ROWS, target, errors);
                quant.encodeRopeKv(e, norm, b.v.shape, b.v.data, V_ROWS, target, errors);
            }
            written = true;
            foldedLayers++;
        } else if (m == 1 && b.qkv != null) {   // Phase 3 prototype: one dispatch for q|k|v, then views of its 6,144 outputs
            project(e,norm,b.qkv,qkv,1,Epilogue.NONE,null,null,reconstruct);
            qIn = qSlice = qkv.slice(0, 2L * D);
            kIn = kSlice = qkv.slice(2L * D, 2L * KD);
            vIn = vSlice = qkv.slice(2L * (D + KD), 2L * KD);
        } else {
            project(e,norm,b.q,q,m,Epilogue.NONE,null,null,reconstruct);
            project(e,norm,b.k,k,m,Epilogue.NONE,null,null,reconstruct);
            project(e,norm,b.v,v,m,Epilogue.NONE,null,null,reconstruct);
        }
        try {
        if (!written && target != null && foldMode == Fold.FALLBACK) {
            // Phase 3 fallback: one dispatch for rope, rope and kv.write, bit for bit
            ropeKv.encode(e, qIn, kIn, vIn, 1, H, target, errors);
            written = true;
            fallbackLayers++;
        } else if (!written) {
            // GGUF Q and K rows are already permuted to the GGML adjacent-pair convention.
            rope.encode(e,qIn,positions,ropeTable,freq,qr,Rope.Shape.of(m,H,HD,Rope.Layout.INTERLEAVED),errors);
            rope.encode(e,kIn,positions,ropeTable,freq,kr,Rope.Shape.of(m,KV,HD,Rope.Layout.INTERLEAVED),errors);
        }
        attention(e, segments, i, vIn, errors, written);
        } finally {
            if (qSlice != null) { qSlice.close(); kSlice.close(); vSlice.close(); }
        }
        project(e,tokenOutput,b.o,mid,m,Epilogue.NONE.withResidual(),null,in,reconstruct);
        norms.encode(e,Norms.Kind.RMS,mid,null,null,b.n2,null,norm,Norms.Shape.of(m,D,epsilon));
        // GGUF validation fixes both weights to the same Q4_K dimensions. Respect a caller's reproducible TILED policy.
        if (m != 1 || !tryFusedUpGate(e, b)) {
            project(e,norm,b.up,up,m,Epilogue.NONE,null,null,reconstruct);
            project(e,norm,b.gate,gate,m,Epilogue.NONE.withActivation(Epilogue.Activation.SILU).withGate(),up,null,reconstruct);
        }
        project(e,gate,b.down,out,m,Epilogue.NONE.withResidual(),null,mid,reconstruct);
    }

    private void attend(GpuCommandEncoder e, int i, Rows segment, GpuBuffer keyRows, GpuBuffer valueRows,
            GpuBuffer queryRows, GpuBuffer outputRows, GpuCommandEncoder.ErrorBatch errors, boolean written) {
        int m = segment.count(), start = segment.start();
        var seq = segment.sequence();
        // Non-finite keys or values fail the step (KERNEL_ERROR): C2.4's row invariance assumes finite K/V. (Folded or
        // fallback: the same check ran where the keys and values were stored.)
        if (!written) {
            if (errors != null) cache.write(e,i,seq,start,keyRows,valueRows,m,HD,KD,errors);
            else cache.write(e,i,seq,start,keyRows,valueRows,m,HD,KD);
        }
        float scale=(float)(1/Math.sqrt(HD));
        if (decodeAttention != null && m <= C24_ROWS) {
            if (m == 1) {
                decodeAttention.encode(e,queryRows,cache,i,seq,outputRows,H,1,0,scale,decodePartials);
            } else {
                var headView=StridedView.of(0,new long[]{H,m,HD},new long[]{HD,D,1});
                var headDest=StridedView.of(0,new long[]{H,m,HD},new long[]{(long)m*HD,HD,1});
                cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,queryRows,headView,heads,headDest);
                decodeAttention.encode(e,heads,cache,i,seq,attnOutput,H,m,0,scale,decodePartials);
                var tokenView=StridedView.of(0,new long[]{m,H,HD},new long[]{HD,(long)m*HD,1});
                var tokenDest=StridedView.of(0,new long[]{m,H,HD},new long[]{D,HD,1});
                cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,attnOutput,tokenView,outputRows,tokenDest);
            }
            return;
        }
        if (prefillAttention != null && m > C25_ABOVE_ROWS) {
            var headView=StridedView.of(0,new long[]{H,m,HD},new long[]{HD,D,1});
            var headDest=StridedView.of(0,new long[]{H,m,HD},new long[]{(long)m*HD,HD,1});
            cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,queryRows,headView,heads,headDest);
            prefillAttention.encode(e,heads,cache,i,seq,attnOutput,H,m,0,scale);
            var tokenView=StridedView.of(0,new long[]{m,H,HD},new long[]{HD,(long)m*HD,1});
            var tokenDest=StridedView.of(0,new long[]{m,H,HD},new long[]{D,HD,1});
            cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,attnOutput,tokenView,outputRows,tokenDest);
            return;
        }
        var shape=new AttentionF16.Shape(H,m,start+m,HD,scale,true,KV,start+m);
        if (m==1) {
            attention.encode(e,queryRows,cache,i,seq,outputRows,shape);
        } else {
            var headView=StridedView.of(0,new long[]{H,m,HD},new long[]{HD,D,1});
            var headDest=StridedView.of(0,new long[]{H,m,HD},new long[]{(long)m*HD,HD,1});
            cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,queryRows,headView,heads,headDest);
            attention.encode(e,heads,cache,i,seq,attnOutput,shape);
            var tokenView=StridedView.of(0,new long[]{m,H,HD},new long[]{HD,(long)m*HD,1});
            var tokenDest=StridedView.of(0,new long[]{m,H,HD},new long[]{D,HD,1});
            cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,attnOutput,tokenView,outputRows,tokenDest);
        }
    }

    record Input(PagedKvCache.Sequence sequence, int[] ids, int offset, int count) {}

    /** The fused single-row Q4_K up/gate route where the device supports it; separate projections otherwise. */
    private boolean tryFusedUpGate(GpuCommandEncoder encoder, Layer layer) {
        if (!fusedUpGateAvailable || quant.algorithm(FFN_DECODE, layer.up.shape) != QuantizedGemm.Algorithm.SKINNY) return false;
        try {
            captureInput(encoder, layer.up, norm, 1);
            captureInput(encoder, layer.gate, norm, 1);
            quant.encodeFusedQ4kUpGate(encoder, norm, layer.up.shape, layer.up.data, layer.gate.shape, layer.gate.data, gate);
            return true;
        } catch (ComputeException failure) {
            if (failure.code() != ComputeException.Code.UNSUPPORTED) throw failure;
            fusedUpGateAvailable = false;
            return false;
        }
    }

    /** Validated input and output rows are relative to this caller's array and this batch respectively. */
    float[][] append(PagedKvCache.Sequence seq, int[] ids, int offset, int count, int[] outputs, boolean reconstruct) {
        return append(List.of(new Input(seq, ids, offset, count)), outputs, reconstruct);
    }

    /** The session layer validates token IDs, positions and capacity before submitting. */
    float[][] append(List<Input> inputs, int[] outputs, boolean reconstruct) {
        return run(inputs, outputs, reconstruct, null).logits();
    }

    /**
     * Appends one segment and draws the next token on the device (C2.7): the last row's logits stay on the GPU, and only
     * the token is read back. The draw is keyed on the absolute position of the token drawn (the sequence length after
     * the append).
     */
    int appendAndDraw(PagedKvCache.Sequence seq, int[] ids, int offset, int count, Sampler.Settings settings, boolean reconstruct) {
        return appendAndDraw(seq, ids, offset, count, settings, reconstruct, null);
    }

    /**
     * As {@link #appendAndDraw(PagedKvCache.Sequence, int[], int, int, Sampler.Settings, boolean)}, drawing from
     * fl(l + b) where {@code bias} gives b (C2.7: bias, then -inf at masked tokens; null draws from l). The logits are
     * checked finite first, in every build: the sum of l - l over the row must be 0, else the step throws (a bias's bits
     * equal C2.7's order only for finite logits). A separate dispatch pair in 2b; 0.2.1 folds it into the sampler.
     */
    int appendAndDraw(PagedKvCache.Sequence seq, int[] ids, int offset, int count, Sampler.Settings settings, boolean reconstruct,
            LogitBias bias) {
        return run(List.of(new Input(seq, ids, offset, count)), new int[] {count - 1}, reconstruct, settings, bias).token();
    }

    /**
     * Phase 4 verify: appends one pass of {@code count <= 16} rows (C2.2: SKINNY and C2.4, so every row's logits and KV
     * equal decoding it alone) and draws a token after every row on the device. Row {@code j}'s draw is keyed on
     * {@code start + j + 1}, the absolute position its token takes, which is the draw {@link #appendAndDraw} (or a
     * pipelined one-row step) makes after rows {@code 0..j} are appended one at a time. Only the tokens are read back.
     * Synchronous, as every pass of more than one row: the caller submits it with no step in flight, and the next step
     * takes its input from the host (the device-side gather reads row 0's token only).
     */
    int[] appendAndDrawRows(PagedKvCache.Sequence seq, int[] ids, int offset, int count, Sampler.Settings settings, boolean reconstruct) {
        if (count < 1 || count > C24_ROWS) throw new IllegalArgumentException("A verify pass has 1-" + C24_ROWS + " rows: " + count);
        int[] rows = new int[count];
        for (int j = 0; j < count; j++) rows[j] = j;
        return run(List.of(new Input(seq, ids, offset, count)), rows, reconstruct, settings, null).tokens();
    }

    /**
     * Phase 4: shortens {@code seq} to {@code tokens} after a verify pass and keeps the {@code pages} it held before the
     * pass. Truncation releases every page past {@code tokens}, admitted ones (Phase 2b) among them, so those are admitted
     * again: an admission made before a speculative generation still holds after it, as after plain generation. No step
     * may be in flight (the page table can change).
     */
    void rollback(PagedKvCache.Sequence seq, int tokens, int pages) {
        cache.truncate(seq, tokens);
        long spare = (long) pages * PAGE - tokens;
        if (spare > 0) admit(seq, Math.toIntExact(spare));   // the released pages are free: no growth, no refusal
    }

    /**
     * Whether {@code rows} more positions of {@code seq} fit under the KV ceiling, with a growth if one is needed (Phase 4:
     * a verify pass never needs pages that plain generation, one row at a time, wouldn't get).
     */
    boolean fits(PagedKvCache.Sequence seq, int rows) {
        var stats = cache.stats();
        return stats.pages() - stats.free() + (long) cache.pagesNeeded(seq, rows) <= maxPages;
    }

    /** Test hook: whether the finiteness check accepts {@code row} (written to the logits buffer, then checked). */
    boolean logitsFinite(float[] row) {
        if (row.length != VOCAB) throw new IllegalArgumentException("row width");
        var bytes = ByteBuffer.allocate(4 * VOCAB).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(row);
        try (var e = device.encoder()) {
            try (var first = logits.slice(0, 4L * VOCAB)) { e.upload(first, bytes.array()); }
            var read = checkFinite(e);
            try (var s = device.queue().submit(e)) { await(s); return finite(read); }
        }
    }

    /** Test hook: per-dispatch GPU times of a biased draw's extra work (finiteness check and bias add), profiled alone. */
    List<LlamaModel.DispatchTime> profileBiasPath(LogitBias bias) {
        try (var e = device.encoder()) {
            e.profile();
            e.upload(logitBias, bias.deviceBytes());
            checkFinite(e);
            var view = StridedView.of(0, new long[] {1, VOCAB}, new long[] {VOCAB, 1});
            elementwise.binary(e, org.dynamisengine.gpu.kernels.Elementwise.Binary.ADD, logits, view, logitBias, view, biased, view);
            loadedBias = null;
            try (var s = device.queue().submit(e)) {
                await(s);
                return s.dispatchTimings().stream()
                        .map(d -> new LlamaModel.DispatchTime(d.label() == null ? "" : d.label(), d.time().toNanos())).toList();
            }
        }
    }

    private static final int FINITE_ROWS = 501;   // VOCAB = 501 x 256

    private GpuReadback checkFinite(GpuCommandEncoder e) {
        var view = StridedView.of(0, new long[] {1, VOCAB}, new long[] {VOCAB, 1});
        elementwise.binary(e, org.dynamisengine.gpu.kernels.Elementwise.Binary.SUB, logits, view, logits, view, finiteScratch, view);
        // two levels, so the sum runs on many threadgroups: VOCAB = 501 rows of 256, then the 501 row sums (NaN propagates)
        var rows = StridedView.of(0, new long[] {FINITE_ROWS, VOCAB / FINITE_ROWS}, new long[] {VOCAB / FINITE_ROWS, 1});
        reduce.rows(e, org.dynamisengine.gpu.kernels.Reduce.Op.SUM, finiteScratch, rows, finiteSum, StridedView.contiguous(4, FINITE_ROWS));
        // the total goes to the (consumed) scratch: one dispatch may not read and write the same buffer
        reduce.rows(e, org.dynamisengine.gpu.kernels.Reduce.Op.SUM, finiteSum, StridedView.of(4, new long[] {1, FINITE_ROWS}, new long[] {FINITE_ROWS, 1}),
                finiteScratch, StridedView.contiguous(1));
        try (var sum = finiteScratch.slice(0, 4)) { return e.download(sum); }
    }

    private static boolean finite(GpuReadback read) {
        return ByteBuffer.wrap(read.bytes()).order(ByteOrder.LITTLE_ENDIAN).getFloat(0) == 0f;   // NaN != 0
    }

    /** A step's logits read back, and the tokens its device draw wrote: one per drawn row (empty without a draw). */
    private record Outcome(float[][] logits, int[] tokens) {
        /** The drawn token of a one-row draw; -1 without a draw. */
        int token() { return tokens.length == 0 ? -1 : tokens[0]; }
    }

    private Outcome run(List<Input> inputs, int[] outputs, boolean reconstruct, Sampler.Settings draw) {
        return run(inputs, outputs, reconstruct, draw, null);
    }

    private Outcome run(List<Input> inputs, int[] outputs, boolean reconstruct, Sampler.Settings draw, LogitBias bias) {
        try (var pending = submit(inputs, false, outputs, reconstruct, draw, bias)) { return complete(pending, true); }
    }

    /** Whether generate() pipelines its steps (Phase 3): on by default, off while capturing projections. */
    boolean pipelining() { return pipelineGenerate && capture == null; }

    /** Turns decode pipelining on or off between requests; turning it on uploads the packed embedding table once. */
    void pipelineGenerate(boolean on) {
        pipelineGenerate = on;
        if (on) embeddingTable();
    }

    private void embeddingTable() {
        if (embedBuffer != null) return;
        var packed = file.matrix("token_embd.weight");
        if (packed.matrix().rows() != VOCAB || packed.matrix().cols() != D) throw new IllegalArgumentException("token_embd shape");
        embedTable = Embedding.Table.quantized(packed.matrix());
        embedBuffer = upload(packed.bytes());
        embedding = Embedding.create(device, Precision.FP16);
    }

    /** One submitted step awaiting {@link #complete}: its encoder, submission and readbacks stay open until then. */
    final class Pending implements AutoCloseable {
        private final GpuCommandEncoder encoder;
        private final GpuSubmission submission;
        private final GpuReadback[] reads;
        private final GpuReadback drawn, finiteRead;
        private final LogitBias bias;
        private final boolean uploadBias, profiled;
        private final int count, outputs;
        private final long started;

        private Pending(GpuCommandEncoder encoder, GpuSubmission submission, GpuReadback[] reads, GpuReadback drawn, GpuReadback finiteRead,
                        LogitBias bias, boolean uploadBias, boolean profiled, int count, int outputs, long started) {
            this.encoder = encoder; this.submission = submission; this.reads = reads; this.drawn = drawn; this.finiteRead = finiteRead;
            this.bias = bias; this.uploadBias = uploadBias; this.profiled = profiled; this.count = count; this.outputs = outputs;
            this.started = started;
        }

        @Override public void close() {
            try { submission.close(); } finally { encoder.close(); }
        }
    }

    /** Pipelined generate(): submits a draw over the given rows (host ids); complete it with {@link #completeDraw}. */
    Pending submitDraw(PagedKvCache.Sequence seq, int[] ids, int offset, int count, Sampler.Settings settings, boolean reconstruct, LogitBias bias) {
        return submit(List.of(new Input(seq, ids, offset, count)), false, new int[] {count - 1}, reconstruct, settings, bias);
    }

    /**
     * Pipelined generate(): submits a one-row draw whose input is the token the previously submitted step drew, gathered
     * on the device; the host need not know it yet. The caller ensures no growth is pending ({@link #growthPending}).
     */
    Pending submitDrawFromDevice(PagedKvCache.Sequence seq, Sampler.Settings settings, LogitBias bias) {
        return submit(List.of(new Input(seq, null, 0, 1)), true, new int[] {0}, false, settings, bias);
    }

    /** Awaits a submitted draw and returns its token (and sets {@link #lastStep}). */
    int completeDraw(Pending pending) {
        try (pending) { return complete(pending, true).token(); }
    }

    /**
     * Awaits a draw submitted past a stop and discards its token and its finiteness check: only its KV write stands,
     * which equals the unpipelined final append of the stop token (the same layer dispatches on the same input).
     */
    void discard(Pending pending) {
        try (pending) { complete(pending, false); }
    }

    /**
     * The retirement-window hook's wait ({@link #retirementWindow}): spins until the last submitted step has signalled
     * its end-of-step fence. It reads the fence's value only, never polls the runtime, so the step in flight isn't
     * retired meanwhile. Fails closed if the step doesn't signal within {@link #TIMEOUT}.
     */
    private void awaitStepInFlight() {
        long target = stepSignal;
        if (target == 0) return;   // nothing submitted yet
        long deadline = System.nanoTime() + TIMEOUT.toNanos();
        while (stepFence.value() < target) {
            if (System.nanoTime() - deadline > 0) throw new IllegalStateException("the step in flight did not signal within " + TIMEOUT);
            Thread.onSpinWait();
        }
        windowWaits++;
    }

    /** Test hook: the sampler's ring counters (the sampler race, 2026-12-14). */
    Sampler.RingStats samplerRing() { return sampler.ringStats(); }

    /** Test hook: device-token steps that waited for the step in flight to signal (0 unless the retirement-window hook is on). */
    long retirementWindowWaits() { return windowWaits; }

    /** Whether {@code rows} more positions of {@code seq} need a pool growth (1R rule 1: drain the pipeline first). */
    boolean growthPending(PagedKvCache.Sequence seq, int rows) {
        return cache.pagesNeeded(seq, rows) > cache.stats().free();
    }

    /**
     * Whether one more position of {@code seq} takes a page: a new page (one in 64 tokens), a shared page's copy, or a
     * growth ({@link #growthPending} implies it). The host writes that page's table entry, and DynamisGPU won't map a
     * buffer that a step in flight is bound to, so the pipeline drains first (rule 1, widened 2026-12-13).
     */
    boolean pagePending(PagedKvCache.Sequence seq) {
        return cache.pagesNeeded(seq, 1) > 0;
    }

    /** Test hook: the gather's FP16 rows for {@code ids}, as bytes (row t at 2 * D * t). */
    byte[] gatherEmbeddings(int[] ids) {
        embeddingTable();
        var bytes = ByteBuffer.allocate(4 * ids.length).order(ByteOrder.LITTLE_ENDIAN);
        for (int id : ids) bytes.putInt(id);
        try (var tokens = device.allocate(new BufferDescriptor(4L * ids.length, EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
             var rows = device.allocate(new BufferDescriptor(2L * D * ids.length, EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE), Placement.PRIVATE));
             var e = device.encoder()) {
            e.upload(tokens, bytes.array());
            embedding.encode(e, tokens, ids.length, embedTable, embedBuffer, rows, D);
            var read = e.download(rows);
            try (var s = device.queue().submit(e)) { await(s); return read.bytes(); }
        }
    }

    /**
     * Output rows of the last submitted device draw: 1 for a decode step, up to 16 for a verify pass (Phase 4). A
     * device-token step gathers the token at row 0 of the token buffer, so it may follow only a one-row draw.
     */
    private int drawnRows;

    private Pending submit(List<Input> inputs, boolean deviceToken, int[] outputs, boolean reconstruct, Sampler.Settings draw, LogitBias bias) {
        if (bias != null && draw == null) throw new IllegalArgumentException("A logit bias applies to a device draw");
        if (draw != null && (inputs.size() != 1 || outputs.length > C24_ROWS || bias != null && outputs.length != 1))
            throw new IllegalArgumentException("A device draw takes one segment's rows (at most " + C24_ROWS + "; with a bias, one row)");
        if (deviceToken && (inputs.size() != 1 || inputs.getFirst().count() != 1 || embedBuffer == null))
            throw new IllegalStateException("a device-token step is one row, with the embedding table uploaded");
        if (deviceToken && drawnRows != 1)
            throw new IllegalStateException("a device-token step gathers the token of a one-row draw: the last draw had " + drawnRows + " rows");
        long started = System.nanoTime();
        int count = 0;
        var segments = new ArrayList<Rows>(inputs.size());
        for (var segment : inputs) {
            if (segment.count() <= 0) throw new IllegalArgumentException("Empty packed segment");
            segments.add(new Rows(segment.sequence(), segment.sequence().tokens(), count, segment.count()));
            count = Math.addExact(count, segment.count());
        }
        if (count == 0 || count > BATCH) throw new IllegalArgumentException("Invalid packed row count");
        growFor(segments);
        var input = deviceToken ? null : ByteBuffer.allocate(2 * D * count).order(ByteOrder.LITTLE_ENDIAN);
        var pos = ByteBuffer.allocate(4 * count).order(ByteOrder.LITTLE_ENDIAN);
        for (var segment : inputs) {
            for (int i = 0; i < segment.count(); i++) {
                if (!deviceToken) {
                    for (float value : file.embedding(segment.ids()[segment.offset() + i])) {
                        input.putShort(Float.floatToFloat16(value));
                    }
                }
                pos.putInt(segment.sequence().tokens()+i);
            }
        }
        captured.clear();
        var e = device.encoder();
        boolean submitted = false;
        try {
            boolean profiled = profileDispatches;
            if (profiled) e.profile();
            // one error batch per single-row step: three slots per layer, and the device-side gather's (no allocation)
            var errors = count == 1 ? e.batchErrors(layers.length * ERROR_SLOTS_PER_LAYER + (deviceToken ? 1 : 0)) : null;
            if (deviceToken) {
                // The previous step's sampler wrote its token at token[0]; the queue runs steps in order.
                e.label("embed");
                embedding.encode(e, token, 1, embedTable, embedBuffer, x0, D, errors);
                e.label(null);
                try (var p = positions.slice(0, pos.capacity())) { e.upload(p, pos.array()); }
            } else {
                try (var dst = x0.slice(0, input.capacity()); var p = positions.slice(0, pos.capacity())) {
                    e.upload(dst, input.array()).upload(p, pos.array());
                }
            }
            for (var segment : segments) cache.reserve(e, segment.sequence(), segment.count());
            var kv = cache.stats();
            highWaterPages = Math.max(highWaterPages, kv.pages() - kv.free());
            if (count == 1) { foldedLayers = 0; fallbackLayers = 0; }
            for (int i=0; i<layers.length; i++) layer(e, segments, i, count, i%2==0 ? x0 : x1, i%2==0 ? x1 : x0, errors, reconstruct);
            var reads = new GpuReadback[draw == null ? outputs.length : 0];
            GpuReadback drawn = null, finiteRead = null;
            boolean uploadBias = bias != null && bias != loadedBias;
            // Output rows go through the final norm one at a time, then the head in groups of up to 16 rows (one read of
            // the head per group); a device draw takes the last row alone, or every row of a verify pass (Phase 4: one
            // group, the check above).
            for (int g0 = 0; g0 < outputs.length; g0 += C24_ROWS) {
                int g = Math.min(C24_ROWS, outputs.length - g0);
                // Phase 3 (the maintainer, 2026-12-13): the final norm and the vocab head carry their own labels in a
                // profile ("final-norm/norm.rms", "head/qgemm..."), apart from the layers' norms and GEMVs. Labels change
                // no arithmetic.
                e.label("final-norm");
                for (int j = 0; j < g; j++) {
                    try (var row = x0.slice(2L * D * outputs[g0 + j], 2L * D); var normed = norm.slice(2L * D * j, 2L * D)) {
                        norms.encode(e, Norms.Kind.RMS, row, null, null, finalNorm, null, normed, Norms.Shape.of(1,D,epsilon));
                    }
                }
                e.label("head");
                project(e, norm, head, logits, g, Epilogue.NONE, null, null,reconstruct);
                e.label(null);
                if (draw == null) {
                    for (int j = 0; j < g; j++) {
                        try (var row = logits.slice(4L * VOCAB * j, 4L * VOCAB)) { reads[g0 + j] = e.download(row); }
                    }
                } else {
                    var last = segments.getLast();
                    GpuBuffer from = logits;
                    if (bias != null) {
                        if (uploadBias) e.upload(logitBias, bias.deviceBytes());
                        finiteRead = checkFinite(e);
                        var view = StridedView.of(0, new long[] {1, VOCAB}, new long[] {VOCAB, 1});
                        elementwise.binary(e, org.dynamisengine.gpu.kernels.Elementwise.Binary.ADD, logits, view, logitBias, view, biased, view);
                        from = biased;
                    }
                    if (stepFence != null && deviceToken) awaitStepInFlight();
                    // the token drawn after output row r takes absolute position start + r + 1 (C2.7): for a one-row draw
                    // (the last row), the sequence length after the append; for a verify pass, each row's next position
                    var draws = new Sampler.Draw[g];
                    for (int j = 0; j < g; j++) draws[j] = new Sampler.Draw(draw, last.start() + outputs[g0 + j] + 1);
                    sampler.encode(e, from, token, Sampler.Shape.of(g, VOCAB), List.of(draws));
                    try (var t = token.slice(0, 4L * g)) { drawn = e.download(t); }
                }
            }
            long signal = stepSignal + 1;
            if (stepFence != null) e.signal(stepFence, signal);   // after the sampler's own signal: the last command
            var submission = device.queue().submit(e);
            submitted = true;
            if (stepFence != null) stepSignal = signal;
            if (draw != null) drawnRows = outputs.length;
            return new Pending(e, submission, reads, drawn, finiteRead, bias, uploadBias, profiled, count, outputs.length, started);
        } finally {
            if (!submitted) e.close();
        }
    }

    /** Awaits a submitted step and reads its results back; {@code check} false skips the finiteness check (a discard). */
    private Outcome complete(Pending p, boolean check) {
        await(p.submission);
        for (var c : captured) capture.accept(c.weight(), c.row().bytes());
        var result = new float[p.reads.length][];
        for (int j=0; j<p.reads.length; j++) {
            result[j] = new float[VOCAB];
            ByteBuffer.wrap(p.reads[j].bytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(result[j]);
        }
        if (check && p.finiteRead != null && !finite(p.finiteRead))
            throw new IllegalStateException("Non-finite logits at a biased draw: C2.7's bias order holds only for finite logits");
        if (p.uploadBias) loadedBias = p.bias;
        int[] drawnTokens = new int[0];
        if (p.drawn != null) {   // a draw's readback: one token per output row
            drawnTokens = new int[p.outputs];
            ByteBuffer.wrap(p.drawn.bytes()).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(drawnTokens);
        }
        long gpuNs = p.submission.gpuTime().map(Duration::toNanos).orElse(-1L);
        var dispatches = p.profiled ? p.submission.dispatchTimings().stream()
                .map(d -> new LlamaModel.DispatchTime(d.label() == null ? "" : d.label(), d.time().toNanos())).toList()
                : List.<LlamaModel.DispatchTime>of();
        lastStep = new LlamaModel.StepTiming(p.count, p.outputs, System.nanoTime() - p.started, gpuNs, dispatches);
        return new Outcome(result, drawnTokens);
    }
    @Override public void close() {
        if (dense != null) dense.close();
        if (unpack != null) unpack.close();
        if (decodeAttention != null) decodeAttention.close();
        if (prefillAttention != null) prefillAttention.close();
        sampler.close();
        if (ropeKv != null) ropeKv.close();
        if (stepFence != null) stepFence.close();
        if (embedding != null) embedding.close();
        cache.close(); attention.close(); quant.close(); skinny.close(); headGemm.close(); headSkinny.close(); elementwise.close(); reduce.close(); cast.close(); rope.close(); norms.close();
        for (var b:buffers.reversed()) b.close();
    }
}
