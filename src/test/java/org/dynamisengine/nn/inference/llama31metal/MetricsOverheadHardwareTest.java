package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import jdk.jfr.Recording;
import org.dynamisengine.nn.gpu.primitives.Sampler;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3·O gate, overhead (the maintainer, 2026-12-14 18:20: "overhead is under 0.5% of a 4K decode step"). A timing
 * test, so opt-in: {@code -Dnnjava.test.gguf=MODEL -Dexpresso.metricsOverhead=true}; run it alone, under the GPU lock,
 * outside any other timing window, with the display as the timing protocol asks (design note 8d). It never calls pmset.
 * <p>
 * Method: the 4K fixture prompt's first 4095 tokens are appended once; each run truncates back to them and calls
 * generate() on token 4095 for 128 new tokens (greedy by default), pipelined as shipped, so every step attends 4,096 to
 * 4,223 keys. Arms: metrics off and on ({@link LlamaModel#collectMetrics}), interleaved ABBA over the pairs after warm-up
 * runs of both. Per run, the median of generate()'s own inter-token times ({@link LlamaModel.GenerationTiming}, recorded
 * with or without metrics). Overhead = the median over pairs of (median on / median off) - 1; the gate: below 0.005.
 * Every run must draw the same tokens (metrics change no bit), at least 64 steps.
 * <p>
 * Also reported: the pooled medians, the pairs' p10-p90, and the recorder's own host cost per step measured in this JVM
 * (the work collecting adds to a step, against the off arm's step time). Options: {@code expresso.metricsOverhead.pairs}
 * (default 12), {@code .warmup} (2 per arm), {@code .tokens} (bench/fixtures/tokens-4k.csv), {@code .temperature} (0) and
 * {@code .seed} (0), {@code .jfr=true} (a JFR recording of the engine's events during the on arm), {@code .out=DIR}
 * (runs.csv, gaps.csv and overhead.properties for the script's judge).
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
@EnabledIfSystemProperty(named = "expresso.metricsOverhead", matches = "true")
class MetricsOverheadHardwareTest {
    private static final int DEPTH = 4096, NEW = 128, MIN_STEPS = 64;
    static final double LIMIT = 0.005;

    private record Run(int pair, int slot, boolean on, int[] tokens, long[] gaps, long medianNs, double meanNs, long ttftNs) {}

    private static int[] fixture(Path csv, int n) throws Exception {
        var lines = Files.readAllLines(csv);
        assertEquals("position,input_token", lines.getFirst(), "token inventory header");
        assertTrue(lines.size() - 1 >= n, "the fixture has " + (lines.size() - 1) + " tokens, not " + n);
        int[] ids = new int[n];
        for (int i = 0; i < n; i++) {
            var f = lines.get(i + 1).split(",");
            assertEquals(i, Integer.parseInt(f[0]), "token position");
            ids[i] = Integer.parseInt(f[1]);
        }
        return ids;
    }

    private static long median(long[] values) {
        long[] s = values.clone();
        Arrays.sort(s);
        return s[(s.length + 1) / 2 - 1];
    }

    private static double medianOf(double[] values) {
        double[] s = values.clone();
        Arrays.sort(s);
        return s.length % 2 == 1 ? s[s.length / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
    }

    private static double quantile(double[] values, double q) {
        double[] s = values.clone();
        Arrays.sort(s);
        return s[Math.min(s.length - 1, Math.max(0, (int) Math.ceil(q * s.length) - 1))];
    }

    private static Run measure(LlamaModel model, LlamaModel.Session s, int token, boolean on, boolean jfr, double temperature,
                               long seed, int pair, int slot) {
        s.truncate(DEPTH - 1);
        model.collectMetrics(on);
        Recording recording = null;
        if (on && jfr) {
            recording = new Recording();
            for (String e : new String[] {"Prefill", "DecodeStep", "Sampler", "KvGrowth", "Admission"})
                recording.enable("org.dynamisengine.expresso." + e);
            recording.start();
        }
        int[] tokens;
        try {
            tokens = s.generate(new int[] {token}, NEW, temperature, seed);
        } finally {
            if (recording != null) recording.close();
            model.collectMetrics(false);
        }
        var timing = s.lastGeneration();
        long[] gaps = timing.interTokenNs();
        assertTrue(gaps.length >= MIN_STEPS, "only " + tokens.length + " tokens drawn (end of generation): set expresso.metricsOverhead.seed/temperature");
        return new Run(pair, slot, on, tokens, gaps, median(gaps), Arrays.stream(gaps).average().orElse(-1), timing.timeToFirstTokenNs());
    }

    /** The recorder's host cost per generate() step in this JVM: what collecting adds to each step's host work. */
    private static double recorderNsPerStep() {
        var m = new Metrics(4_920_000_000L, Metrics.KV_BYTES_PER_TOKEN, Metrics.DEFAULT_REFERENCE_GBPS);
        m.enableEvents();
        var settings = new Sampler.Settings(0f, 0, 1f, 0);
        int n = 500_000;
        double best = Double.MAX_VALUE;
        for (int round = 0; round < 5; round++) {
            long t = System.nanoTime();
            for (int i = 0; i < n; i++) {
                m.decodeStep(true, DEPTH + (i & 127), 12_500_000 + (i % 89) * 1000, 11_500_000);
                m.draw(DEPTH + (i & 127), 1000 + i % 5000, settings, false);
            }
            best = Math.min(best, (System.nanoTime() - t) / (double) n);
        }
        return best;
    }

    @Test void collectingMetricsCostsLessThanHalfAPercentOfA4kStep() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int pairs = Integer.getInteger("expresso.metricsOverhead.pairs", 12), warmup = Integer.getInteger("expresso.metricsOverhead.warmup", 2);
        double temperature = Double.parseDouble(System.getProperty("expresso.metricsOverhead.temperature", "0"));
        long seed = Long.getLong("expresso.metricsOverhead.seed", 0L);
        boolean jfr = Boolean.getBoolean("expresso.metricsOverhead.jfr");
        String outDir = System.getProperty("expresso.metricsOverhead.out");
        assertTrue(pairs >= 4, "at least 4 pairs");
        int[] prompt = fixture(Path.of(System.getProperty("expresso.metricsOverhead.tokens", "bench/fixtures/tokens-4k.csv")), DEPTH);
        var runs = new ArrayList<Run>();
        String attention;
        try (var model = LlamaModel.open(file, DEPTH + NEW + 64); var s = model.session()) {
            assertTrue(model.pipelinesGenerate(), "pipelined, as shipped");
            attention = model.attentionKernels();
            s.append(Arrays.copyOf(prompt, DEPTH - 1));
            int token = prompt[DEPTH - 1];
            for (int w = 0; w < warmup; w++) {
                measure(model, s, token, false, jfr, temperature, seed, -1, 0);
                measure(model, s, token, true, jfr, temperature, seed, -1, 1);
            }
            for (int p = 0; p < pairs; p++) {
                boolean first = p % 2 == 1;   // ABBA: off-on, on-off, ...
                runs.add(measure(model, s, token, first, jfr, temperature, seed, p, 0));
                runs.add(measure(model, s, token, !first, jfr, temperature, seed, p, 1));
            }
        }
        // metrics change no bit: every run drew the same tokens
        for (var r : runs) assertArrayEquals(runs.getFirst().tokens(), r.tokens(), "pair " + r.pair() + (r.on() ? " on" : " off") + ": tokens");

        double[] ratios = new double[pairs];
        for (int p = 0; p < pairs; p++) {
            int pair = p;
            var off = runs.stream().filter(r -> r.pair() == pair && !r.on()).findFirst().orElseThrow();
            var on = runs.stream().filter(r -> r.pair() == pair && r.on()).findFirst().orElseThrow();
            ratios[p] = (double) on.medianNs() / off.medianNs();
        }
        double overhead = medianOf(ratios) - 1;
        long pooledOff = median(runs.stream().filter(r -> !r.on()).flatMapToLong(r -> Arrays.stream(r.gaps())).toArray());
        long pooledOn = median(runs.stream().filter(Run::on).flatMapToLong(r -> Arrays.stream(r.gaps())).toArray());
        double hostNs = recorderNsPerStep();
        String verdict = overhead < LIMIT ? "PASS" : "FAIL";

        var props = new StringBuilder();
        props.append("depth=").append(DEPTH).append('\n').append("new_tokens=").append(NEW).append('\n')
                .append("steps_per_run=").append(runs.getFirst().gaps().length).append('\n')
                .append("pairs=").append(pairs).append('\n').append("warmup_per_arm=").append(warmup).append('\n')
                .append("temperature=").append(temperature).append('\n').append("seed=").append(seed).append('\n')
                .append("jfr_recording_on_arm=").append(jfr).append('\n').append("attention=").append(attention).append('\n')
                .append(String.format(Locale.ROOT, "overhead_fraction=%.6f%n", overhead))
                .append(String.format(Locale.ROOT, "ratio_median=%.6f%nratio_p10=%.6f%nratio_p90=%.6f%n", 1 + overhead,
                        quantile(ratios, 0.10), quantile(ratios, 0.90)))
                .append("pooled_median_off_ns=").append(pooledOff).append('\n').append("pooled_median_on_ns=").append(pooledOn).append('\n')
                .append(String.format(Locale.ROOT, "pooled_overhead_fraction=%.6f%n", (double) pooledOn / pooledOff - 1))
                .append(String.format(Locale.ROOT, "recorder_ns_per_step=%.1f%n", hostNs))
                .append(String.format(Locale.ROOT, "recorder_fraction_of_step=%.8f%n", hostNs / pooledOff))
                .append(String.format(Locale.ROOT, "limit=%.4f%n", LIMIT)).append("verdict=").append(verdict).append('\n');
        if (outDir != null) {
            Path out = Files.createDirectories(Path.of(outDir));
            var csv = new StringBuilder("pair,slot,arm,tokens,steps,median_gap_ns,mean_gap_ns,ttft_ns\n");
            var gaps = new StringBuilder("pair,arm,index,gap_ns\n");
            for (var r : runs) {
                String arm = r.on() ? "on" : "off";
                csv.append(String.format(Locale.ROOT, "%d,%d,%s,%d,%d,%d,%.1f,%d%n", r.pair(), r.slot(), arm, r.tokens().length, r.gaps().length,
                        r.medianNs(), r.meanNs(), r.ttftNs()));
                for (int i = 0; i < r.gaps().length; i++) gaps.append(r.pair()).append(',').append(arm).append(',').append(i).append(',').append(r.gaps()[i]).append('\n');
            }
            Files.writeString(out.resolve("runs.csv"), csv.toString());
            Files.writeString(out.resolve("gaps.csv"), gaps.toString());
            Files.writeString(out.resolve("overhead.properties"), props.toString());
        }
        System.out.print("metrics overhead at 4K:\n" + props);
        assertTrue(overhead < LIMIT, String.format(Locale.ROOT, "metrics overhead %.4f%% of a 4K step (limit %.2f%%)", overhead * 100, LIMIT * 100));
    }
}
