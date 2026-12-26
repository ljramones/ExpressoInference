package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.SplittableRandom;
import org.dynamisengine.nn.gpu.primitives.Sampler;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 2b gate, masks and bias (Larry, 2026-12-12): a device draw from fl(l + b) gives the token that C2.7's order gives
 * on the host (bias, then -inf at masked tokens, then {@link Sampler#reference}), bit for bit, in both numeric modes; the
 * neutral bias (-0.0) draws what no bias draws; the finiteness check refuses +inf, -inf and NaN logits; NaN and +inf
 * biases and an all-masked vocabulary are refused. Prints the check's and the addition's per-step GPU time.
 */
class LogitBiasHardwareTest {
    private static final int V = MetalGraph.VOCAB;

    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static int argmax(float[] l) {
        int best = 0;
        for (int i = 1; i < l.length; i++) if (l[i] > l[best]) best = i;
        return best;
    }

    @Test void biasesAndMasksAreValidated() {
        float[] nan = new float[V], inf = new float[V];
        nan[7] = Float.NaN;
        inf[9] = Float.POSITIVE_INFINITY;
        assertThrows(IllegalArgumentException.class, () -> LogitBias.bias(nan));
        assertThrows(IllegalArgumentException.class, () -> LogitBias.bias(inf));
        assertThrows(IllegalArgumentException.class, () -> LogitBias.bias(new float[5]));
        var all = new BitSet();
        all.set(0, V);
        assertThrows(IllegalArgumentException.class, () -> LogitBias.mask(all));
        float[] minusInf = new float[V];
        minusInf[3] = Float.NEGATIVE_INFINITY;   // -inf is allowed: it masks
        assertEquals(Float.NEGATIVE_INFINITY, LogitBias.bias(minusInf).values()[3]);
        float[] neutral = LogitBias.of(null, null).values();
        for (float b : neutral) assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(b));
    }

    @EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
    @Test void deviceDrawsEqualC27OrderInBothModes() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefix = prompt(300, 41);
        int next = 4321, position = prefix.length + 1;
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT
                    ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            try (var model = LlamaModel.open(file, 4096, mode); var base = model.session()) {
                base.append(prefix);
                float[] l;
                try (var f = base.fork(precision)) { l = f.append(new int[] {next}, 0)[0]; }
                for (float x : l) assertTrue(Float.isFinite(x));
                int top = argmax(l);
                var r = new SplittableRandom(97);
                var biases = new ArrayList<LogitBias>();
                var names = new ArrayList<String>();
                var half = new BitSet();
                for (int i = 0; i < V; i++) if (r.nextBoolean()) half.set(i);
                float[] random = new float[V];
                for (int i = 0; i < V; i++) random[i] = (float) (r.nextDouble() * 10 - 5);
                var topMasked = new BitSet();
                topMasked.set(top);
                float[] lift = new float[V];
                java.util.Arrays.fill(lift, -0.0f);
                lift[12345] = 60f;
                biases.add(LogitBias.of(null, null)); names.add("neutral");
                biases.add(LogitBias.mask(half)); names.add("half masked");
                biases.add(LogitBias.bias(random)); names.add("random bias");
                biases.add(LogitBias.of(random, half)); names.add("bias and mask");
                biases.add(LogitBias.mask(topMasked)); names.add("top-1 masked");
                biases.add(LogitBias.bias(lift)); names.add("one token lifted");
                List<Sampler.Settings> settings = List.of(Sampler.Settings.greedy(), new Sampler.Settings(0.7f, 0, 1f, 11),
                        new Sampler.Settings(1.0f, 0, 1f, 12), new Sampler.Settings(1.5f, 0, 1f, 13));
                int compared = 0;
                for (var s : settings) {
                    int plain;
                    try (var f = base.fork(precision)) { plain = f.generate(new int[] {next}, 1, s.temperature(), s.seed())[0]; }
                    assertEquals(Sampler.reference(l, 0, V, new Sampler.Draw(s, position)), plain, mode + " " + s + ": no bias");
                    for (int b = 0; b < biases.size(); b++) {
                        int device;
                        try (var f = base.fork(precision)) { device = f.generate(new int[] {next}, 1, s.temperature(), s.seed(), biases.get(b))[0]; }
                        int host = Sampler.reference(biases.get(b).apply(l), 0, V, new Sampler.Draw(s, position));
                        assertEquals(host, device, mode + " " + s + " " + names.get(b));
                        if (b == 0) assertEquals(plain, device, "the neutral bias draws what no bias draws");
                        if (s.temperature() == 0 && b == 4) assertNotEquals(top, device, "greedy with the top token masked");
                        if (s.temperature() == 0 && b == 5) assertEquals(12345, device, "greedy with one token lifted");
                        compared++;
                    }
                }
                System.out.printf("logit bias %s: %d biased draws equal C2.7's host order%n", mode, compared);

                Field g = LlamaModel.class.getDeclaredField("graph");
                g.setAccessible(true);
                var graph = (MetalGraph) g.get(model);
                assertTrue(graph.logitsFinite(l), "finite logits pass");
                float[] edge = l.clone();
                edge[0] = -0.0f; edge[1] = Float.MAX_VALUE; edge[2] = -Float.MAX_VALUE; edge[3] = Float.MIN_VALUE;
                assertTrue(graph.logitsFinite(edge), "-0.0, +-MAX_VALUE and subnormals are finite");
                for (float bad : new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN}) {
                    for (int at : new int[] {0, 77777, V - 1}) {
                        float[] x = l.clone();
                        x[at] = bad;
                        assertFalse(graph.logitsFinite(x), bad + " at " + at);
                    }
                }

                for (int rep = 0; rep < 3; rep++) {
                    var times = graph.profileBiasPath(biases.get(3));
                    long sum = times.stream().mapToLong(LlamaModel.DispatchTime::gpuNs).sum();
                    if (rep == 2) System.out.printf("logit bias %s: per biased step, finiteness check + bias add = %.1f us GPU %s%n", mode, sum / 1e3,
                            times.stream().map(d -> d.label() + " " + String.format("%.1f", d.gpuNs() / 1e3)).toList());
                }
                model.profileDispatches(true);
                try (var f = base.fork(precision)) { f.generate(new int[] {next}, 1, 0.0, 0, biases.get(3)); }
                var step = model.lastStep();
                model.profileDispatches(false);
                // the step ends: head, [finiteness: SUB, SUM], bias ADD, the sampler's passes; the check and the add are the
                // two (three) dispatches between the head and the sampler
                var ds = step.dispatches();
                var tail = new StringBuilder();
                for (int i = Math.max(0, ds.size() - 9); i < ds.size(); i++)
                    tail.append(String.format("%n    %-40s %8.1f us", ds.get(i).label(), ds.get(i).gpuNs() / 1e3));
                System.out.printf("logit bias %s: %.2f ms step; last dispatches:%s%n", mode, step.gpuNs() / 1e6, tail);
            }
        }
    }
}
