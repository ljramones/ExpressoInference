package org.dynamisengine.nn.inference.llama31metal;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordingFile;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3·O gate, bits (the maintainer, 2026-12-14 18:20: "bits are unchanged with metrics on"). In both numeric modes, the
 * same work runs with metrics off, on (with a JFR recording of every engine event, and each request's receipt built), and
 * off again, on one model; every logit row is compared bit for bit (raw float bits), and every token and session length:
 * <ul>
 *   <li>prompt passes (a 512-row chunk and the rest) with logit rows, and logits steps across a page boundary;</li>
 *   <li>an admission; generate() pipelined and unpipelined, sampled and greedy, with a logit bias and mask, and with an
 *       extra stop token; a next turn's every row;</li>
 *   <li>a packed pair of questions (ingestQuestions, then finish);</li>
 *   <li>on a growing model with a KV ceiling: a pipelined generate() during which the pools grow, then a refused
 *       admission, then a next turn (fresh models for off and on, so each grows the same way).</li>
 * </ul>
 * Also: metrics are off at open unless {@code -Dexpresso.metrics=true}; with them on, steady-state steps allocate no
 * device buffers; the snapshot, requests and receipts describe the work (the model digest is checked against the file's
 * SHA-256). The four frozen captures with {@code -Dexpresso.metrics=true} are the script's other half
 * (phase3/observability-2026-12-14). With {@code -Dexpresso.metricsBits.out=DIR} the receipts and snapshots are written
 * there for the script's cross-check of the shader manifest.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class MetricsBitsHardwareTest {
    private static final String PREFIX = "org.dynamisengine.expresso.";
    private static final String[] EVENTS = {"Prefill", "DecodeStep", "Sampler", "KvGrowth", "Admission"};

    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static int[] all(int n) { return IntStream.range(0, n).toArray(); }

    private static LlamaModel.PrefillPrecision precision(LlamaModel.NumericMode mode) {
        return mode == LlamaModel.NumericMode.FAST_EXACT ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
    }

    /** Everything a run produced that has bits; receipts and request summaries only when metrics were on. */
    private record Outcome(List<float[]> logits, List<int[]> tokens, List<Integer> lengths,
                           List<Receipt> receipts, List<LlamaModel.RequestMetrics> requests) {}

    private static byte[] bits(float[] v) {
        var b = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float x : v) b.putInt(Float.floatToRawIntBits(x));
        return b.array();
    }

    private static void assertSame(String what, Outcome a, Outcome b) {
        assertEquals(a.logits().size(), b.logits().size(), what + ": logit rows");
        for (int i = 0; i < a.logits().size(); i++) {
            if (!Arrays.equals(bits(a.logits().get(i)), bits(b.logits().get(i)))) {
                int at = Arrays.mismatch(bits(a.logits().get(i)), bits(b.logits().get(i))) / 4;
                fail(what + ": logit row " + i + " differs first at token " + at);
            }
        }
        assertEquals(a.tokens().size(), b.tokens().size(), what + ": requests");
        for (int i = 0; i < a.tokens().size(); i++) assertArrayEquals(a.tokens().get(i), b.tokens().get(i), what + ": tokens of request " + i);
        assertEquals(a.lengths(), b.lengths(), what + ": session lengths");
    }

    private record Request(int[] prompt, int max, double temperature, long seed, LogitBias bias, boolean pipelined, int[] stops) {}

    private static LogitBias bias() {
        var masked = new BitSet();
        for (int t = 0; t < 30000; t += 3) masked.set(t);
        float[] b = new float[MetalGraph.VOCAB];
        for (int t = 0; t < b.length; t++) b[t] = (t % 7) * 0.25f;
        return LogitBias.of(b, masked);
    }

    private static void generate(LlamaModel model, LlamaModel.Session s, Request r, boolean metrics, List<int[]> tokens,
                                 List<Integer> lengths, List<Receipt> receipts, List<LlamaModel.RequestMetrics> requests) {
        model.pipelineGenerate(r.pipelined());
        int start = s.position();
        int[] out = s.generate(r.prompt(), r.max(), r.temperature(), r.seed(), r.bias(), r.stops());
        tokens.add(out);
        lengths.add(s.position());
        if (!metrics) {
            assertNull(s.lastRequest(), "no summary without metrics");
            assertNull(s.lastReceipt(), "no receipt without metrics");
            return;
        }
        var q = s.lastRequest();
        var receipt = s.lastReceipt();
        assertNotNull(q);
        assertNotNull(receipt);
        assertEquals(start, q.startPosition());
        assertEquals(r.prompt().length, q.promptTokens());
        assertEquals(out.length, q.generatedTokens());
        assertEquals(r.pipelined(), q.pipelined());
        assertTrue(q.timeToFirstTokenNs() > 0);
        if (out.length > 1) {
            assertTrue(q.interTokenP50Ns() > 0 && q.interTokenP50Ns() <= q.interTokenP95Ns() && q.interTokenP95Ns() <= q.interTokenP99Ns());
            assertTrue(q.decodeGpuNs() > 0, "the device's timestamps");
            assertTrue(q.floorFraction() > 0 && q.floorFraction() < 1.2, "fraction of the floor: " + q.floorFraction());
        }
        var expected = LlamaModel.isEndOfGeneration(out[out.length - 1]) ? LlamaModel.FinishReason.END_TOKEN
                : Arrays.stream(r.stops()).anyMatch(t -> t == out[out.length - 1]) ? LlamaModel.FinishReason.STOP_TOKEN
                : LlamaModel.FinishReason.LENGTH;
        assertEquals(expected, q.finishReason());
        assertTrue(expected != LlamaModel.FinishReason.LENGTH || out.length == r.max(), "LENGTH only at the limit");
        var rq = receipt.request();
        assertEquals(start, rq.startPosition());
        assertEquals(Identity.sha256(r.prompt()), rq.promptDigest());
        assertEquals(Identity.sha256(out), rq.outputDigest());
        assertEquals(r.max(), rq.maxNewTokens());
        assertEquals(expected, rq.finishReason());
        var sampling = receipt.sampling();
        if (r.temperature() == 0) {
            assertEquals(0f, sampling.temperature());
            assertEquals(0L, sampling.seed(), "greedy: the sampler's settings after defaults");
        } else {
            assertEquals((float) r.temperature(), sampling.temperature());
            assertEquals(r.seed(), sampling.seed());
        }
        assertEquals(r.bias() != null, sampling.logitBiasDigest() != null);
        int[] stops = r.stops().clone();
        Arrays.sort(stops);
        assertArrayEquals(stops, sampling.extraStops());
        assertEquals(r.pipelined(), receipt.execution().pipelined());
        receipts.add(receipt);
        requests.add(q);
    }

    private static Outcome run(LlamaModel model, LlamaModel.PrefillPrecision precision, boolean metrics) {
        model.collectMetrics(metrics);
        assertEquals(metrics, model.collectsMetrics());
        var logits = new ArrayList<float[]>();
        var tokens = new ArrayList<int[]>();
        var lengths = new ArrayList<Integer>();
        var receipts = new ArrayList<Receipt>();
        var requests = new ArrayList<LlamaModel.RequestMetrics>();
        try (var s = model.openSession(precision)) {
            logits.addAll(List.of(s.append(prompt(700, 5), 0, 63, 64, 511, 699)));   // a 512-row chunk and 188 rows
            for (int i = 0; i < 80; i++) logits.add(s.decode(4000 + i));             // positions 700-779: a page boundary
            s.admit(400);
            generate(model, s, new Request(prompt(30, 9), 48, 0.7, 11L, null, true, new int[0]), metrics, tokens, lengths, receipts, requests);
            generate(model, s, new Request(prompt(30, 10), 48, 0.7, 12L, null, false, new int[0]), metrics, tokens, lengths, receipts, requests);
            generate(model, s, new Request(prompt(30, 11), 24, 0, 0L, null, true, new int[0]), metrics, tokens, lengths, receipts, requests);
            generate(model, s, new Request(prompt(30, 12), 24, 0.7, 13L, bias(), true, new int[0]), metrics, tokens, lengths, receipts, requests);
            int stop = tokens.getFirst().length > 5 ? tokens.getFirst()[5] : 1234;   // a STOP_TOKEN finish if it recurs; checked either way
            generate(model, s, new Request(prompt(30, 13), 40, 0.7, 14L, null, true, new int[] {stop}), metrics, tokens, lengths, receipts, requests);
            logits.addAll(List.of(s.append(prompt(24, 14), all(24))));
            lengths.add(s.position());
        }
        try (var a = model.openSession(precision); var c = model.openSession(precision)) {
            a.append(prompt(100, 15));
            c.append(prompt(90, 16));
            var qa = a.question(prompt(40, 17));
            var qc = c.question(prompt(30, 18));
            model.ingestQuestions(List.of(qa, qc));
            logits.add(qa.finish());
            logits.add(qc.finish());
            lengths.add(a.position());
            lengths.add(c.position());
        }
        model.pipelineGenerate(true);
        return new Outcome(logits, tokens, lengths, receipts, requests);
    }

    private static Recording record() {
        var recording = new Recording();
        for (String e : EVENTS) recording.enable(PREFIX + e);
        recording.start();
        return recording;
    }

    private static Map<String, Long> events(Recording recording) throws Exception {
        recording.stop();
        Path file = Files.createTempFile("metrics-bits", ".jfr");
        try {
            recording.dump(file);
            return RecordingFile.readAllEvents(file).stream().map(e -> e.getEventType().getName())
                    .filter(n -> n.startsWith(PREFIX)).collect(Collectors.groupingBy(n -> n.substring(PREFIX.length()), Collectors.counting()));
        } finally {
            recording.close();
            Files.deleteIfExists(file);
        }
    }

    private static String fileSha256(Path file) throws Exception {
        var md = MessageDigest.getInstance("SHA-256");
        try (InputStream in = Files.newInputStream(file)) {
            byte[] buffer = new byte[1 << 20];
            for (int n; (n = in.read(buffer)) > 0; ) md.update(buffer, 0, n);
        }
        return HexFormat.of().formatHex(md.digest());
    }

    private static void write(String name, String text) throws Exception {
        String dir = System.getProperty("expresso.metricsBits.out");
        if (dir == null) return;
        Files.createDirectories(Path.of(dir));
        Files.writeString(Path.of(dir).resolve(name), text);
    }

    @Test void metricsChangeNoBitInEitherMode() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        String fileDigest = fileSha256(file);
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = precision(mode);
            try (var model = LlamaModel.open(file, 4096, mode)) {
                assertEquals(Boolean.getBoolean(Metrics.PROPERTY), model.collectsMetrics(), "off unless -Dexpresso.metrics=true");
                var off = run(model, precision, false);
                var recording = record();
                Outcome on;
                Map<String, Long> events;
                try {
                    on = run(model, precision, true);
                } finally {
                    events = events(recording);
                }
                var again = run(model, precision, false);
                assertSame(mode + ": metrics on against off", off, on);
                assertSame(mode + ": off again, after collecting", off, again);

                var m = model.metrics();
                assertFalse(m.collecting());
                assertEquals(5, m.requests());
                assertTrue(m.prefillPasses() >= 2 && m.decodeSteps() >= 80 && m.kvAppends() > 0, m.toString());
                assertEquals(1, m.admissions());
                assertTrue(m.pagesAdmitted() > 0);
                assertTrue(m.decodeFloorFraction() > 0 && m.decodeFloorFraction() < 1.2, m.toString());
                for (String e : new String[] {"Prefill", "DecodeStep", "Sampler", "Admission"})
                    assertTrue(events.getOrDefault(e, 0L) > 0, "JFR " + e + " events: " + events);
                long draws = on.requests().stream().mapToLong(LlamaModel.RequestMetrics::generatedTokens).sum();
                assertEquals(draws, events.get("Sampler"), "one Sampler event per drawn token");

                var receipt = on.receipts().getFirst();
                assertEquals(mode, receipt.numericMode());
                assertEquals(fileDigest, receipt.modelDigest(), "the model digest is the file's SHA-256");
                assertEquals(fileDigest, model.modelDigest());
                assertTrue(receipt.tokenizerDigest().matches("[0-9a-f]{64}"));
                assertNull(receipt.chatTemplateDigest());
                assertTrue(receipt.shaderManifestDigest().matches("[0-9a-f]{64}"));
                assertEquals("v2", receipt.contractVersion());
                assertEquals(4096, receipt.execution().capacity());
                assertEquals(512, receipt.execution().prefillPassRows());
                assertEquals(precision, receipt.execution().prefillPrecision());
                assertEquals(model.attentionKernels(), "decode=" + receipt.execution().routes().get("attention.decode")
                        + ", prefill=" + receipt.execution().routes().get("attention.prefill"));
                for (var r : on.receipts()) {
                    assertEquals(receipt.modelDigest(), r.modelDigest());
                    assertEquals(receipt.execution().device(), r.execution().device());
                }
                String tag = mode.name().toLowerCase(java.util.Locale.ROOT);
                write("receipt-" + tag + ".txt", receipt.toText());
                write("metrics-" + tag + ".txt", m + "\n" + on.requests().stream().map(Object::toString).collect(Collectors.joining("\n")) + "\n");
                System.out.printf("metrics bits %s: %d logit rows, %d requests bit-identical off/on/off; events %s; floor %.3f%n",
                        mode, off.logits().size(), off.tokens().size(), events, m.decodeFloorFraction());
            }
        }
    }

    /** One growing model's run: a pipelined generate() during which the pools grow, a refused admission, a next turn. */
    private static Outcome growing(Path file, LlamaModel.NumericMode mode, boolean metrics, List<Map<String, Long>> events,
                                   List<LlamaModel.MetricsSnapshot> snapshots) throws Exception {
        var precision = precision(mode);
        // pools start with 4 pages and may grow to 8 (512 tokens); the request needs 6
        try (var model = LlamaModel.openGrowing(file, 4096, 256, 8 * MetalGraph.PAGE_BYTES, mode)) {
            model.collectMetrics(metrics);
            var recording = metrics ? record() : null;
            var logits = new ArrayList<float[]>();
            var tokens = new ArrayList<int[]>();
            var lengths = new ArrayList<Integer>();
            try (var s = model.openSession(precision)) {
                model.pipelineGenerate(true);
                tokens.add(s.generate(prompt(200, 23), 120, 0.7, 3L));
                lengths.add(s.position());
                assertThrows(KvCapacityException.class, () -> s.admit(1000), "beyond the ceiling");
                lengths.add(s.position());
                logits.addAll(List.of(s.append(prompt(24, 29), all(24))));
                lengths.add(s.position());
            } finally {
                if (recording != null) events.add(events(recording));
            }
            assertFalse(model.kvGrowths().isEmpty(), "the pools grew");
            if (metrics) snapshots.add(model.metrics());
            return new Outcome(logits, tokens, lengths, List.of(), List.of());
        }
    }

    @Test void metricsChangeNoBitWhenThePoolsGrowOrRefuse() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var events = new ArrayList<Map<String, Long>>();
            var snapshots = new ArrayList<LlamaModel.MetricsSnapshot>();
            var off = growing(file, mode, false, events, snapshots);
            var on = growing(file, mode, true, events, snapshots);
            assertSame(mode + ": growth and refusal, metrics on against off", off, on);
            var m = snapshots.getFirst();
            assertTrue(m.kvGrowths() > 0 && m.kvGrowthPauseNs() > 0, m.toString());
            assertEquals(1, m.admissionRefusals());
            assertTrue(m.refusals() >= 1);
            assertTrue(events.getFirst().getOrDefault("KvGrowth", 0L) > 0, "JFR KvGrowth events: " + events);
            assertTrue(events.getFirst().getOrDefault("Admission", 0L) > 0, "the refused admission's event: " + events);
            System.out.printf("metrics bits %s: growth (%d) and refusal bit-identical off/on; events %s%n", mode, m.kvGrowths(), events.getFirst());
        }
    }

    @Test void collectingAllocatesNoDeviceBuffersPerStep() throws Exception {
        System.setProperty(AllocationCounter.PROPERTY, "true");
        try {
            var file = Path.of(System.getProperty("nnjava.test.gguf"));
            for (var mode : LlamaModel.NumericMode.values()) {
                try (var model = LlamaModel.open(file, 4096, mode); var s = model.session()) {
                    model.collectMetrics(true);
                    var counter = model.allocations;
                    assertNotNull(counter, "the counter is on");
                    s.append(prompt(300, 3));
                    s.generate(new int[] {4000}, 4, 0.8, 7);   // warm-up: lazily created scratch, ring slots
                    s.lastReceipt();                           // a receipt reads identities, never the device
                    counter.reset();
                    int steps = 80;
                    s.generate(new int[] {4001}, steps, 0.8, 8);
                    long generate = counter.total();
                    counter.reset();
                    for (int i = 0; i < steps; i++) s.append(new int[] {5000 + i}, 0);
                    long decode = counter.total();
                    s.lastReceipt();
                    long receipt = counter.total() - decode;
                    assertEquals(0, generate, mode + ": generate() steps with metrics on allocate " + counter.byLabel());
                    assertEquals(0, decode, mode + ": decode steps with metrics on allocate " + counter.byLabel());
                    assertEquals(0, receipt, mode + ": a receipt allocates on the device");
                    System.out.printf("metrics allocations %s: 0 over %d generate() and %d decode steps with metrics on%n", mode, steps, steps);
                }
            }
        } finally {
            System.clearProperty(AllocationCounter.PROPERTY);
        }
    }
}
