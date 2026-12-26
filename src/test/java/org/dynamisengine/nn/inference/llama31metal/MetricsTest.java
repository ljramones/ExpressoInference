package org.dynamisengine.nn.inference.llama31metal;

import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.stream.Collectors;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;
import org.dynamisengine.nn.gpu.primitives.Sampler;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3·O, CPU only: the metrics recorder's arithmetic (the rolling median and the slow-step rule, pass classification,
 * request summaries, the floor accounting), its cost per step (no allocation without a JFR recording; host time far
 * below 0.5% of a 4K step) and its JFR events. The GPU checks are MetricsBitsHardwareTest and MetricsOverheadHardwareTest.
 */
class MetricsTest {
    private static final long WEIGHTS = 4_000_000_000L;

    private static Metrics metrics() { return new Metrics(WEIGHTS, Metrics.KV_BYTES_PER_TOKEN, 500.0); }

    /** The median of a window as the nearest rank (the ceil(n/2)-th smallest), by sorting: the reference. */
    private static long median(List<Long> window) {
        var sorted = window.stream().sorted().toList();
        return sorted.get((sorted.size() + 1) / 2 - 1);
    }

    @Test void theRollingMedianEqualsASortedWindowAtEveryStep() {
        var r = new SplittableRandom(3);
        for (int capacity : new int[] {1, 2, 5, 64}) {
            var window = new Metrics.RollingMedian(capacity);
            var values = new ArrayList<Long>();
            assertEquals(-1, window.median());
            for (int i = 0; i < 1000; i++) {
                long v = r.nextInt(8) == 0 ? 12_000_000 : 12_000_000 + r.nextInt(400_000);   // repeats, like real step times
                window.add(v);
                values.add(v);
                var tail = values.subList(Math.max(0, values.size() - capacity), values.size());
                assertEquals(tail.size(), window.size());
                assertEquals(median(tail), window.median(), "capacity " + capacity + ", step " + i);
            }
        }
    }

    @Test void aStepIsSlowAbove105PercentOfThePreviousStepsMedianOnceTheWindowHas16() {
        var m = metrics();
        for (int i = 0; i < Metrics.MIN_SAMPLES - 1; i++) assertFalse(m.decodeStep(true, 4096 + i, 1_000_000, 900_000));
        assertFalse(m.decodeStep(true, 5000, 5_000_000, 900_000), "fewer than 16 previous steps: never flagged");
        // 16 previous steps; the window's median is 1,000,000 (15 of them)
        assertFalse(m.decodeStep(true, 5001, 1_050_000, 900_000), "exactly 105% is not slow");
        assertTrue(m.decodeStep(true, 5002, 1_050_001, 900_000), "above 105% is slow");
        assertEquals(1, m.slowSteps);
        // the logits window is separate: a slow-looking logits step isn't flagged until its own window fills
        assertFalse(m.decodeStep(false, 5003, 9_000_000, 900_000));
        assertEquals(1, m.logitsWindowSize());
        assertEquals(Metrics.MIN_SAMPLES + 2, m.generateWindowSize());
    }

    @Test void theWindowSlides() {
        var m = metrics();
        for (int i = 0; i < Metrics.WINDOW; i++) m.decodeStep(true, 100, 2_000_000, -1);
        for (int i = 0; i < Metrics.WINDOW; i++) m.decodeStep(true, 100, 1_000_000, -1);   // the level drops
        assertEquals(1_000_000, m.generateMedianNs(), "the old level has left the window");
        assertTrue(m.decodeStep(true, 100, 1_060_000, -1));
    }

    @Test void passesAreClassifiedByRowsAndLogitRows() {
        var m = metrics();
        m.pass(512, 0, 512, 90_000_000, 80_000_000);     // a prefill chunk
        m.pass(300, 5, 812, 60_000_000, 55_000_000);     // a prefill pass with logit rows
        m.pass(1, 0, 813, 11_000_000, 10_000_000);       // a KV-only append (generate()'s last token)
        m.pass(1, 1, 814, 13_000_000, 12_000_000);       // a logits step
        m.promptPass(1, 1, 815, 14_000_000, 12_500_000); // generate()'s first step, one row: still prompt processing
        assertEquals(3, m.prefillPasses);
        assertEquals(813, m.prefillRows);
        assertEquals(164_000_000, m.prefillWallNs);
        assertEquals(147_500_000, m.prefillGpuNs);
        assertEquals(1, m.kvAppends);
        assertEquals(1, m.decodeSteps);
        assertEquals(13_000_000, m.decodeWallNs);
        assertEquals(m.bytesAt(814), m.decodeBytes);
        var last = m.lastStep();
        assertFalse(last.generate());
        assertEquals(814, last.keys());
        assertEquals(1_000_000, last.hostGapNs());
        assertEquals((double) m.bytesAt(814) / 13_000_000, last.bandwidthGBps(), 1e-12);
        assertEquals(last.bandwidthGBps() / 500.0, last.floorFraction(), 1e-12);
    }

    @Test void bytesPerStepAreTheWeightsPlusTheKeysKv() {
        assertEquals(131_072, Metrics.KV_BYTES_PER_TOKEN, "bench/inputs.json's kv_bytes_per_token");
        assertEquals(WEIGHTS + 131_072L * 4096, metrics().bytesAt(4096));
        assertEquals(WEIGHTS, metrics().bytesAt(-1), "a pass over several sessions reads no attributed KV");
    }

    @Test void percentilesAreNearestRankLikeTheBench() {
        var r = new SplittableRandom(9);
        for (int n = 1; n < 300; n += 7) {
            long[] v = r.longs(n, 0, 1_000_000).toArray();
            long[] sorted = v.clone();
            Arrays.sort(sorted);
            var list = Arrays.stream(v).boxed().toList();
            for (int p : new int[] {50, 95, 99}) assertEquals(benchPercentile(list, p), Metrics.percentile(sorted, p), "n " + n + " p" + p);
        }
        assertEquals(-1, Metrics.percentile(new long[0], 50));
    }

    /** bench/BenchRun.java's percentile, verbatim. */
    private static long benchPercentile(List<Long> values, int p) {
        var sorted = values.stream().sorted().toList();
        return sorted.get(Math.min(sorted.size() - 1, (int) Math.ceil(p / 100.0 * sorted.size()) - 1));
    }

    @Test void aRequestIsSummarizedFromTheTimesGenerateRecorded() {
        var m = metrics();
        int start = 100, prompt = 4000, count = 5;
        long t0 = 1_000_000_000L;
        long[] selected = {t0 + 2_000_000_000L, 0, 0, 0, 0};   // time to first token 2 s
        long[] gaps = {12_000_000, 13_000_000, 12_500_000, 20_000_000};
        for (int i = 1; i < count; i++) selected[i] = selected[i - 1] + gaps[i - 1];
        long[] gpu = {1_500_000_000L, 11_000_000, 11_500_000, 11_000_000, 11_200_000};
        var r = m.request(start, prompt, count, LlamaModel.FinishReason.LENGTH, true, t0, selected, gpu, 1);
        assertEquals(2_000_000_000L, r.timeToFirstTokenNs());
        assertEquals(2000.0, r.promptTokensPerSecond(), 1e-9);
        assertEquals(12_500_000, r.interTokenP50Ns(), "nearest rank: the 2nd of 4");
        assertEquals(20_000_000, r.interTokenP95Ns());
        assertEquals(20_000_000, r.interTokenP99Ns());
        long wall = Arrays.stream(gaps).sum();
        assertEquals(wall, r.decodeWallNs());
        assertEquals(44_700_000, r.decodeGpuNs(), "the steps that drew tokens 1..4");
        assertEquals(wall - 44_700_000, r.decodeHostGapNs());
        assertEquals(4 * 1e9 / wall, r.decodeTokensPerSecond(), 1e-9);
        long bytes = 0;
        for (int i = 1; i < count; i++) bytes += m.bytesAt(start + prompt + i);
        assertEquals(bytes, r.decodeBytes());
        assertEquals((double) bytes / wall, r.bandwidthGBps(), 1e-12);
        assertEquals(r.bandwidthGBps() / 500.0, r.floorFraction(), 1e-12);
        assertEquals(1, r.slowSteps());
        assertTrue(r.pipelined());
        assertEquals(LlamaModel.FinishReason.LENGTH, r.finishReason());
        assertEquals(1, m.requests);
        assertEquals(prompt, m.promptTokens);
        assertEquals(count, m.generatedTokens);
        assertSame(r, m.lastRequest);
    }

    @Test void shortOrUntimedRequestsReportMinusOne() {
        var m = metrics();
        var none = m.request(0, 10, 0, LlamaModel.FinishReason.LENGTH, false, 0, new long[0], new long[0], 0);
        assertEquals(-1, none.timeToFirstTokenNs());
        assertEquals(-1, none.interTokenP50Ns());
        assertEquals(-1, none.decodeGpuNs());
        var one = m.request(0, 10, 1, LlamaModel.FinishReason.END_TOKEN, false, 0, new long[] {5_000_000}, new long[] {4_000_000}, 0);
        assertEquals(5_000_000, one.timeToFirstTokenNs());
        assertEquals(-1, one.interTokenP50Ns());
        assertEquals(0, one.decodeWallNs());
        var untimed = m.request(0, 10, 3, LlamaModel.FinishReason.STOP_TOKEN, false, 0, new long[] {5, 10, 20}, new long[] {-1, -1, -1}, 0);
        assertEquals(-1, untimed.decodeGpuNs(), "no GPU timestamps");
        assertEquals(-1, untimed.decodeHostGapNs());
        assertEquals(15, untimed.decodeWallNs());
    }

    @Test void theReferenceBandwidthDefaultsToTheGatesAndRefusesNonsense() {
        String key = Metrics.REFERENCE_PROPERTY;
        String old = System.getProperty(key);
        try {
            System.clearProperty(key);
            assertEquals(498.7, Metrics.referenceFromProperty());
            System.setProperty(key, "525.7");
            assertEquals(525.7, Metrics.referenceFromProperty());
            for (String bad : new String[] {"0", "-1", "NaN", "Infinity"}) {
                System.setProperty(key, bad);
                assertThrows(IllegalArgumentException.class, Metrics::referenceFromProperty, bad);
            }
        } finally {
            if (old == null) System.clearProperty(key); else System.setProperty(key, old);
        }
    }

    private static long allocated() {
        var mx = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
        return mx.getThreadAllocatedBytes(Thread.currentThread().threadId());
    }

    /** One generate() step's hook work, as LlamaModel's Observation does it: the step, the draw. */
    private static void step(Metrics m, int i, Sampler.Settings settings) {
        m.decodeStep(true, 4096 + (i & 127), 12_000_000 + (i % 97) * 1000, 11_000_000);
        m.draw(4096 + (i & 127), 1000 + i % 5000, settings, false);
    }

    @Test void aStepAllocatesNothingWithoutARecording() {
        var m = metrics();
        m.enableEvents();   // events on, as when collecting; no JFR recording runs
        var settings = new Sampler.Settings(0.7f, 0, 1f, 42);
        long fewest = Long.MAX_VALUE, empty = Long.MAX_VALUE;
        for (int round = 0; round < 8; round++) {
            long before = allocated();
            for (int i = 0; i < 200_000; i++) step(m, i, settings);
            fewest = Math.min(fewest, allocated() - before);
            before = allocated();
            empty = Math.min(empty, allocated() - before);   // what the measurement itself allocates
        }
        System.out.printf("metrics hook: %d bytes allocated over 200,000 steps, net of the measurement's own %d%n", fewest - empty, empty);
        assertEquals(0, fewest - empty, "bytes allocated over 200,000 steps (one object per step would be >= 3.2 MB)");
    }

    @Test void aStepsHostCostIsFarBelowHalfAPercentOfA4kStep() {
        var m = metrics();
        m.enableEvents();
        var settings = new Sampler.Settings(0.7f, 0, 1f, 42);
        int n = 500_000;
        double best = Double.MAX_VALUE;
        for (int round = 0; round < 5; round++) {
            long t = System.nanoTime();
            for (int i = 0; i < n; i++) step(m, i, settings);
            best = Math.min(best, (System.nanoTime() - t) / (double) n);
        }
        // 0.5% of a 4K step (about 12-15 ms per token at 4K): 60-75 us. The recorder's work is far below that; the GPU
        // overhead check (MetricsOverheadHardwareTest) measures the end-to-end effect.
        double budgetNs = 0.005 * 12_000_000;
        System.out.printf("metrics hook: %.0f ns per generate() step = %.5f%% of a 12 ms step (budget %.0f ns)%n", best, best / 120_000, budgetNs);
        assertTrue(best < budgetNs / 20, "hook cost " + best + " ns per step");
    }

    @Test void eventsAreRecordedOnlyWhileARecordingEnablesThem(@TempDir Path dir) throws Exception {
        var m = metrics();
        var settings = new Sampler.Settings(0.7f, 0, 1f, 42);
        String[] names = {"Prefill", "DecodeStep", "Sampler", "KvGrowth", "Admission"};
        try (var recording = new Recording()) {
            for (String n : names) recording.enable("org.dynamisengine.expresso." + n);
            recording.start();
            m.decodeStep(true, 10, 5, 4);   // events not enabled on this recorder yet: nothing recorded
            m.enableEvents();
            m.pass(512, 0, 512, 90_000_000, 80_000_000);
            m.decodeStep(true, 4097, 12_000_000, 11_000_000);
            m.draw(4097, 1234, settings, true);
            m.growth(new LlamaModel.KvGrowth(4, 8, 2_000_000));
            m.admission(300, 5, 9, 16, false);
            m.admission(9_000, 0, 9, 16, true);
            recording.stop();
            Path file = dir.resolve("metrics.jfr");
            recording.dump(file);
            Map<String, List<RecordedEvent>> byType = RecordingFile.readAllEvents(file).stream()
                    .filter(e -> e.getEventType().getName().startsWith("org.dynamisengine.expresso."))
                    .collect(Collectors.groupingBy(e -> e.getEventType().getName().substring("org.dynamisengine.expresso.".length())));
            assertEquals(1, byType.get("Prefill").size());
            assertEquals(512, byType.get("Prefill").getFirst().getInt("rows"));
            var step = byType.get("DecodeStep");
            assertEquals(1, step.size(), "the step before enableEvents() isn't recorded");
            assertEquals(4097, step.getFirst().getInt("keys"));
            assertEquals(12_000_000, step.getFirst().getLong("wallNs"));
            assertEquals(1_000_000, step.getFirst().getLong("hostGapNs"));
            assertEquals(m.bytesAt(4097), step.getFirst().getLong("bytes"));
            var draw = byType.get("Sampler").getFirst();
            assertEquals(1234, draw.getInt("token"));
            assertEquals(42, draw.getLong("seed"));
            assertTrue(draw.getBoolean("biased"));
            assertEquals(8, byType.get("KvGrowth").getFirst().getInt("toPages"));
            var admissions = byType.get("Admission");
            assertEquals(2, admissions.size());
            assertTrue(admissions.stream().anyMatch(e -> e.getBoolean("refused")));
        }
        assertEquals(1, m.admissions);
        assertEquals(5, m.pagesAdmitted);
        assertEquals(1, m.admissionRefusals);
        assertTrue(Files.size(dir.resolve("metrics.jfr")) > 0);
    }
}
