package org.dynamisengine.nn.inference.llama31metal;

import java.util.Arrays;

/**
 * Phase 3·O: the recorder behind {@link LlamaModel#metrics()} (roadmap Phase 3, "Observability slice"; design note 2026-12-12,
 * section 18 item 5). Off by default: {@code -Dexpresso.metrics=true} at open, or {@link LlamaModel#collectMetrics(boolean)}.
 * <p>
 * <b>It cannot change a bit.</b> Every input is a value the host already holds after a step: the step's
 * {@link LlamaModel.StepTiming} (its wall time, taken when the step was built and when its results came back, and the
 * command buffer's GPU time, already read for {@link LlamaModel#lastStep()}), the times generate() already records for
 * {@link LlamaModel.GenerationTiming}, the drawn token, and the KV pool's host-side counters. It runs after a step has
 * completed, on the owner thread, and never touches the device, an encoder, a buffer or a submission, so no dispatch, buffer,
 * order or numeric changes. It takes no timestamps of its own.
 * <p>
 * <b>Cost.</b> Per step: a few additions, one insertion into a 64-entry sorted window (an array shift), and, while a JFR
 * recording has the events enabled, one event commit. No allocation per step without a recording. Per request: one sort
 * of the inter-token times. Everything else (snapshots, receipts and their digests) is computed when asked for, outside
 * any step.
 * <p>
 * Owner-thread only, like the model.
 */
final class Metrics {
    /** {@code -Dexpresso.metrics=true}: models open collecting metrics. */
    static final String PROPERTY = "expresso.metrics";
    /**
     * {@code -Dexpresso.metrics.referenceGBps}: the read bandwidth the floor is priced at, GB/s. Default 498.7, the Phase 3
     * gate's reference for the M4 Max (the 525.7 GB/s pattern is documented, not used: design note section 16).
     */
    static final String REFERENCE_PROPERTY = "expresso.metrics.referenceGBps";
    static final double DEFAULT_REFERENCE_GBPS = 498.7;
    /** KV bytes one decode step reads per key: 32 layers x K and V x 8 heads x 128 x FP16 (bench/inputs.json). */
    static final long KV_BYTES_PER_TOKEN = 32L * 2 * MetalGraph.KV * MetalGraph.HD * 2;
    /** The slow-step rule (roadmap): a step's wall time above 105% of the rolling median of the previous steps. */
    static final int SLOW_PERCENT = 105;
    /** Steps in the rolling window, and the steps it needs before it flags any. */
    static final int WINDOW = 64, MIN_SAMPLES = 16;

    static boolean enabledByProperty() { return Boolean.getBoolean(PROPERTY); }

    static double referenceFromProperty() {
        String value = System.getProperty(REFERENCE_PROPERTY);
        if (value == null) return DEFAULT_REFERENCE_GBPS;
        double gbps = Double.parseDouble(value.trim());
        if (!(gbps > 0) || !Double.isFinite(gbps)) throw new IllegalArgumentException(REFERENCE_PROPERTY + " must be a positive number: " + value);
        return gbps;
    }

    /** JFR events only where the jdk.jfr module is present; initialized when metrics are switched on. */
    private static final class Jfr {
        static final boolean ON = init();

        private static boolean init() {
            try {
                if (ModuleLayer.boot().findModule("jdk.jfr").isEmpty()) return false;
                Class.forName(MetricsEvents.class.getName(), true, Metrics.class.getClassLoader());   // registers the types
                return true;
            } catch (LinkageError | ClassNotFoundException | RuntimeException unavailable) {
                return false;
            }
        }
    }

    private final long weightBytes, kvBytesPerToken;
    private final double referenceGBps;
    private boolean events;
    /** Generate() steps (wall = time since the previous token) and logits steps (wall = StepTiming's): separate windows. */
    private final RollingMedian generateWindow = new RollingMedian(WINDOW), logitsWindow = new RollingMedian(WINDOW);

    long requests, promptTokens, generatedTokens;
    long prefillPasses, prefillRows, prefillWallNs, prefillGpuNs;
    long decodeSteps, decodeWallNs, decodeGpuNs, decodeBytes, slowSteps, kvAppends, discardedSteps;
    long admissions, pagesAdmitted, admissionRefusals;
    /** KV growths already reported as events. */
    int growthsSeen;
    /** The last generate() summarized on this model, any session. */
    LlamaModel.RequestMetrics lastRequest;
    private int lastKeys = -1;
    private long lastWall = -1, lastGpu = -1, lastBytes;
    private boolean lastSlow, lastGenerate;

    /**
     * @param weightBytes bytes of weights one decode step reads (every tensor but the gathered embedding, as bench/report.py)
     * @param kvBytesPerToken KV bytes read per key
     * @param referenceGBps the read bandwidth the floor is priced at
     */
    Metrics(long weightBytes, long kvBytesPerToken, double referenceGBps) {
        if (weightBytes < 0 || kvBytesPerToken < 0 || !(referenceGBps > 0)) throw new IllegalArgumentException("metrics constants");
        this.weightBytes = weightBytes;
        this.kvBytesPerToken = kvBytesPerToken;
        this.referenceGBps = referenceGBps;
    }

    /** Turns the JFR events on (where JFR exists); registers their types the first time. Not called inside a step. */
    void enableEvents() { events = Jfr.ON; }

    long weightBytes() { return weightBytes; }
    long kvBytesPerToken() { return kvBytesPerToken; }
    double referenceGBps() { return referenceGBps; }

    /** Bytes a one-row step reads when its row attends {@code keys} keys: the weights plus that many keys' K and V. */
    long bytesAt(int keys) { return weightBytes + kvBytesPerToken * Math.max(0, keys); }

    /**
     * A completed pass outside generate()'s drawing steps, from its StepTiming: one row with one logit row is a logits step
     * ({@link #decodeStep} with {@code generate} false); one row and no logit rows a KV-only append; anything else a prefill
     * pass.
     */
    void pass(int rows, int outputRows, int keys, long wallNs, long gpuNs) {
        if (rows == 1 && outputRows == 1) {
            decodeStep(false, keys, wallNs, gpuNs);
            return;
        }
        if (rows == 1 && outputRows == 0) kvAppends++;
        else prefill(rows, wallNs, gpuNs);
        if (events) MetricsEvents.prefill(rows, outputRows, keys, wallNs, gpuNs);
    }

    /** generate()'s first step: the prompt's last pass (any rows), which draws token 0. */
    void promptPass(int rows, int outputRows, int keys, long wallNs, long gpuNs) {
        prefill(rows, wallNs, gpuNs);
        if (events) MetricsEvents.prefill(rows, outputRows, keys, wallNs, gpuNs);
    }

    private void prefill(int rows, long wallNs, long gpuNs) {
        prefillPasses++;
        prefillRows += rows;
        prefillWallNs += wallNs;
        if (gpuNs >= 0) prefillGpuNs += gpuNs;
    }

    /**
     * A one-row step that ran the head. Returns whether it was slow: its wall time above {@value #SLOW_PERCENT}% of the
     * median of the previous {@value #WINDOW} steps of its kind (flagged once the window has {@value #MIN_SAMPLES}).
     */
    boolean decodeStep(boolean generate, int keys, long wallNs, long gpuNs) {
        var window = generate ? generateWindow : logitsWindow;
        boolean slow = window.size() >= MIN_SAMPLES && wallNs * 100 > window.median() * SLOW_PERCENT;
        window.add(wallNs);
        long bytes = bytesAt(keys);
        decodeSteps++;
        decodeWallNs += wallNs;
        if (gpuNs >= 0) decodeGpuNs += gpuNs;
        decodeBytes += bytes;
        if (slow) slowSteps++;
        lastKeys = keys;
        lastWall = wallNs;
        lastGpu = gpuNs;
        lastBytes = bytes;
        lastSlow = slow;
        lastGenerate = generate;
        if (events) MetricsEvents.decodeStep(keys, generate, wallNs, gpuNs, gpuNs >= 0 ? wallNs - gpuNs : -1, slow, bytes);
        return slow;
    }

    /** A token generate() drew on the device: an event only. */
    void draw(int position, int token, org.dynamisengine.nn.gpu.primitives.Sampler.Settings settings, boolean biased) {
        if (events) MetricsEvents.draw(position, token, settings.temperature(), settings.topK(), settings.topP(), settings.seed(), biased);
    }

    /** A pipelined step submitted past a stop: its KV write stands, its token is discarded (rule 3). */
    void discarded() { discardedSteps++; }

    void growth(LlamaModel.KvGrowth growth) {
        if (events) MetricsEvents.growth(growth.fromPages(), growth.toPages(), growth.pauseNs());
    }

    void admission(int tokens, int pages, int usedPages, int poolPages, boolean refused) {
        if (refused) admissionRefusals++;
        else {
            admissions++;
            pagesAdmitted += pages;
        }
        if (events) MetricsEvents.admission(tokens, pages, usedPages, poolPages, refused);
    }

    /** The last one-row step that ran the head, or null before the first. */
    LlamaModel.StepMetrics lastStep() {
        if (lastWall < 0) return null;
        return new LlamaModel.StepMetrics(lastGenerate, lastKeys, lastWall, lastGpu, lastGpu >= 0 ? lastWall - lastGpu : -1, lastSlow,
                lastBytes, gbps(lastBytes, lastWall), gbps(lastBytes, lastWall) / referenceGBps);
    }

    long generateMedianNs() { return generateWindow.median(); }
    int generateWindowSize() { return generateWindow.size(); }
    long logitsMedianNs() { return logitsWindow.median(); }
    int logitsWindowSize() { return logitsWindow.size(); }

    /** Bytes per nanosecond is GB/s. */
    static double gbps(long bytes, long ns) { return ns > 0 ? (double) bytes / ns : 0; }

    /**
     * Summarizes one generate() from the times it already recorded: {@code selected[i]} when token i was read back,
     * {@code gpu[i]} the GPU time of the step that drew it. Token i (i >= 1) was drawn by the step that appended token i - 1,
     * whose row attends {@code firstKeys + i} keys. Counts the request.
     */
    LlamaModel.RequestMetrics request(int startPosition, int prompt, int count, LlamaModel.FinishReason reason, boolean pipelined,
                                      long start, long[] selected, long[] gpu, int slow) {
        requests++;
        promptTokens += prompt;
        generatedTokens += count;
        long ttft = count == 0 ? -1 : selected[0] - start;
        int steps = Math.max(0, count - 1);
        long[] gaps = new long[steps];
        long gpuSum = 0, bytes = 0;
        boolean timed = true;
        int firstKeys = startPosition + prompt;
        for (int i = 1; i < count; i++) {
            gaps[i - 1] = selected[i] - selected[i - 1];
            if (gpu[i] >= 0) gpuSum += gpu[i];
            else timed = false;
            bytes += bytesAt(firstKeys + i);
        }
        long wall = count > 1 ? selected[count - 1] - selected[0] : 0;
        long[] sorted = gaps.clone();
        Arrays.sort(sorted);
        double bandwidth = gbps(bytes, wall);
        return lastRequest = new LlamaModel.RequestMetrics(startPosition, prompt, count, reason, pipelined, ttft,
                ttft > 0 ? prompt * 1e9 / ttft : 0,
                percentile(sorted, 50), percentile(sorted, 95), percentile(sorted, 99),
                wall > 0 ? steps * 1e9 / wall : 0, wall, timed && steps > 0 ? gpuSum : -1, timed && steps > 0 ? wall - gpuSum : -1, slow,
                bytes, bandwidth, bandwidth / referenceGBps);
    }

    /** Nearest-rank percentile of sorted values (the bench's rule, BenchRun.percentile); -1 when empty. */
    static long percentile(long[] sorted, int p) {
        if (sorted.length == 0) return -1;
        int rank = (int) Math.ceil(p / 100.0 * sorted.length);
        return sorted[Math.min(sorted.length - 1, Math.max(0, rank - 1))];
    }

    /**
     * A sliding window of the last {@code capacity} values with its median (nearest rank: the ceil(n/2)-th smallest), kept
     * sorted on insertion: no allocation after construction.
     */
    static final class RollingMedian {
        private final long[] ring, sorted;
        private int size, next;

        RollingMedian(int capacity) {
            if (capacity < 1) throw new IllegalArgumentException("capacity");
            ring = new long[capacity];
            sorted = new long[capacity];
        }

        int size() { return size; }

        /** The median of the window, or -1 when empty. */
        long median() { return size == 0 ? -1 : sorted[(size + 1) / 2 - 1]; }

        void add(long value) {
            if (size == ring.length) {
                long old = ring[next];   // the oldest value
                int at = Arrays.binarySearch(sorted, 0, size, old);
                System.arraycopy(sorted, at + 1, sorted, at, size - at - 1);
                size--;
            }
            ring[next] = value;
            next = (next + 1) % ring.length;
            int at = Arrays.binarySearch(sorted, 0, size, value);
            if (at < 0) at = -at - 1;
            System.arraycopy(sorted, at, sorted, at + 1, size - at);
            sorted[at] = value;
            size++;
        }
    }
}
