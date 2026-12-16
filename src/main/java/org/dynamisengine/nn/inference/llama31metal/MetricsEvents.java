package org.dynamisengine.nn.inference.llama31metal;

import jdk.jfr.Category;
import jdk.jfr.DataAmount;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.EventType;
import jdk.jfr.Label;
import jdk.jfr.Name;
import jdk.jfr.StackTrace;
import jdk.jfr.Timespan;

/**
 * Phase 3·O JFR events (roadmap Phase 3, "Observability slice": prefill, decode step, sampler, KV growth, admission). They
 * are emitted only while the model collects metrics ({@link LlamaModel#collectMetrics(boolean)}) and a JFR recording has
 * them enabled; each emission is guarded by its {@link EventType#isEnabled()}, so without a recording nothing is
 * allocated. Every field is a value the host already has: the step's {@link LlamaModel.StepTiming} (its wall time and the
 * command buffer's GPU time), the token generate() read back, and the KV pool's counters. No event reads the device.
 * <p>
 * Only {@link Metrics} touches this class, after it found the {@code jdk.jfr} module present, so the engine runs where it
 * isn't (a module graph without it, or a native image without JFR): the events are then off.
 */
final class MetricsEvents {
    private MetricsEvents() {}

    @Name("org.dynamisengine.expresso.Prefill")
    @Label("Prefill pass")
    @Category({"ExpressoInference"})
    @Description("A prompt or append pass in prefill form (more than one row, or one row that reads no logits)")
    @StackTrace(false)
    static final class Prefill extends Event {
        @Label("Rows") int rows;
        @Label("Output rows") int outputRows;
        @Label("Keys") @Description("Context length the pass's last row attends; -1 for a pass over several sessions") int keys;
        @Label("Wall time") @Description("Building the command to the returned results (StepTiming.wallNs)") @Timespan(Timespan.NANOSECONDS) long wallNs;
        @Label("GPU time") @Description("The command buffer's GPU time from the device's timestamps; -1 without them") @Timespan(Timespan.NANOSECONDS) long gpuNs;
    }

    @Name("org.dynamisengine.expresso.DecodeStep")
    @Label("Decode step")
    @Category({"ExpressoInference"})
    @Description("A one-row step that ran the vocabulary head: a generate() step or a decode()/append() step")
    @StackTrace(false)
    static final class DecodeStep extends Event {
        @Label("Keys") @Description("Context length the step attends (the drawn token's position for generate())") int keys;
        @Label("generate()") @Description("A generate() step (wall = time since the previous token) rather than a logits step") boolean generate;
        @Label("Wall time") @Timespan(Timespan.NANOSECONDS) long wallNs;
        @Label("GPU time") @Timespan(Timespan.NANOSECONDS) long gpuNs;
        @Label("Host gap") @Description("Wall time minus GPU time; -1 without GPU timestamps") @Timespan(Timespan.NANOSECONDS) long hostGapNs;
        @Label("Slow") @Description("Wall time above 105% of the rolling median of the previous steps of the same kind") boolean slow;
        @Label("Bytes read") @Description("Weights plus the KV the step reads, the floor's accounting") @DataAmount long bytes;
    }

    @Name("org.dynamisengine.expresso.Sampler")
    @Label("Device draw")
    @Category({"ExpressoInference"})
    @Description("A token generate() drew on the device (contract v2, C2.7), with the settings it was drawn under")
    @StackTrace(false)
    static final class Sampler extends Event {
        @Label("Position") int position;
        @Label("Token") int token;
        @Label("Temperature") float temperature;
        @Label("Top k") int topK;
        @Label("Top p") float topP;
        @Label("Seed") long seed;
        @Label("Biased") boolean biased;
    }

    @Name("org.dynamisengine.expresso.KvGrowth")
    @Label("KV pool growth")
    @Category({"ExpressoInference"})
    @Description("The KV pools grew (amendment C); the step that needed the pages waited for it")
    @StackTrace(false)
    static final class KvGrowth extends Event {
        @Label("From pages") int fromPages;
        @Label("To pages") int toPages;
        @Label("Pause") @Timespan(Timespan.NANOSECONDS) long pauseNs;
    }

    @Name("org.dynamisengine.expresso.Admission")
    @Label("KV admission")
    @Category({"ExpressoInference"})
    @Description("Session.admit: pages reserved for later appends, or a typed refusal")
    @StackTrace(false)
    static final class Admission extends Event {
        @Label("Tokens") int tokens;
        @Label("Pages admitted") int pagesAdmitted;
        @Label("Used pages") int usedPages;
        @Label("Pool pages") int poolPages;
        @Label("Refused") boolean refused;
    }

    // Registering the types costs tens of ms the first time: this class initializes when metrics are switched on
    // (Metrics.Jfr), never inside a step.
    private static final EventType PREFILL = EventType.getEventType(Prefill.class), DECODE = EventType.getEventType(DecodeStep.class),
            SAMPLER = EventType.getEventType(Sampler.class), GROWTH = EventType.getEventType(KvGrowth.class),
            ADMISSION = EventType.getEventType(Admission.class);

    static void prefill(int rows, int outputRows, int keys, long wallNs, long gpuNs) {
        if (!PREFILL.isEnabled()) return;
        var e = new Prefill();
        e.rows = rows; e.outputRows = outputRows; e.keys = keys; e.wallNs = wallNs; e.gpuNs = gpuNs;
        e.commit();
    }

    static void decodeStep(int keys, boolean generate, long wallNs, long gpuNs, long hostGapNs, boolean slow, long bytes) {
        if (!DECODE.isEnabled()) return;
        var e = new DecodeStep();
        e.keys = keys; e.generate = generate; e.wallNs = wallNs; e.gpuNs = gpuNs; e.hostGapNs = hostGapNs; e.slow = slow; e.bytes = bytes;
        e.commit();
    }

    static void draw(int position, int token, float temperature, int topK, float topP, long seed, boolean biased) {
        if (!SAMPLER.isEnabled()) return;
        var e = new Sampler();
        e.position = position; e.token = token; e.temperature = temperature; e.topK = topK; e.topP = topP; e.seed = seed; e.biased = biased;
        e.commit();
    }

    static void growth(int fromPages, int toPages, long pauseNs) {
        if (!GROWTH.isEnabled()) return;
        var e = new KvGrowth();
        e.fromPages = fromPages; e.toPages = toPages; e.pauseNs = pauseNs;
        e.commit();
    }

    static void admission(int tokens, int pagesAdmitted, int usedPages, int poolPages, boolean refused) {
        if (!ADMISSION.isEnabled()) return;
        var e = new Admission();
        e.tokens = tokens; e.pagesAdmitted = pagesAdmitted; e.usedPages = usedPages; e.poolPages = poolPages; e.refused = refused;
        e.commit();
    }
}
