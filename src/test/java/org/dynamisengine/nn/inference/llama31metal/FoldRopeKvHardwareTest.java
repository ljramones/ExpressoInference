package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.dynamisengine.nn.gpu.primitives.QuantizedGemm;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3 (the maintainer, 2026-12-14): RoPE and the KV write folded into the q|k|v projections
 * ({@code -Dexpresso.foldRopeKv=true}), and the fallback's single RoPE + KV dispatch ({@code =fallback}), give the separate
 * dispatches' results bit for bit, in both numeric modes: the logits of 32 single-row decode steps after a 300-token
 * prefill, then a pipelined generate() (device-gathered tokens, temperature 0.7) and the next turn's logits, which read
 * every key and value the folded steps stored. Arms: the stacked q|k|v with the fold ({@code expresso.fusedQkv=true}, the
 * best arm), the fold on q, k and v apart (fusedQkv off), and the fallback; each against the same flags with the fold off.
 * Each step's dispatch labels show the separate rope and kv.write gone. And the routing rule (the maintainer, 2026-12-14):
 * where DynamisMLKernels refuses the fold (its switch off; no one-row entry, so neither the stacked q|k|v nor q folds),
 * the engine runs the separate GEMV, rope and kv.write sequence with the fold requested, with the same results.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class FoldRopeKvHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    /** One arm's results. */
    private record Run(List<float[]> steps, int[] generated, float[][] nextTurn) {}

    private static long count(List<LlamaModel.DispatchTime> dispatches, String label) {
        return dispatches.stream().filter(d -> d.label().equals(label)).count();
    }

    private static long suffix(List<LlamaModel.DispatchTime> dispatches, String... endings) {
        return dispatches.stream().filter(d -> java.util.Arrays.stream(endings).anyMatch(d.label()::endsWith)).count();
    }

    /**
     * Runs the arm's flags: 32 decode steps (profiled, checking the folded and fallback layer counts and the labels), then a
     * pipelined generate() and the next turn.
     */
    private static Run run(Path file, LlamaModel.NumericMode mode, Map<String, String> flags, int folded, int fallback, long foldDispatches)
            throws Exception {
        var saved = new java.util.HashMap<String, String>();
        for (String key : List.of(MetalGraph.FUSED_QKV_PROPERTY, MetalGraph.FOLD_ROPE_KV_PROPERTY)) {
            saved.put(key, System.getProperty(key));
            System.clearProperty(key);
        }
        flags.forEach(System::setProperty);
        try (var model = LlamaModel.open(file, 4096, mode); var s = model.session()) {
            Field g = LlamaModel.class.getDeclaredField("graph");
            g.setAccessible(true);
            var graph = (MetalGraph) g.get(model);
            model.profileDispatches(true);
            var steps = new ArrayList<float[]>();
            s.append(prompt(300, 21));
            int[] tokens = prompt(33, 22);
            for (int i = 1; i < tokens.length; i++) {
                steps.add(s.append(new int[] {tokens[i]}, 0)[0]);
                var d = model.lastStep().dispatches();
                assertEquals(folded, graph.foldedLayers(), flags + ": folded layers");
                assertEquals(fallback, graph.fallbackLayers(), flags + ": fallback layers");
                long separate = 32 - folded - fallback;
                assertEquals(2 * separate, count(d, "rope"), flags + ": rope dispatches");
                assertEquals(separate, count(d, "kv.write"), flags + ": kv.write dispatches");
                assertEquals(fallback, count(d, "rope-kv.write"), flags + ": fallback dispatches");
                assertEquals(foldDispatches, suffix(d, ".fold", ".fold-k", ".fold-v"), flags + ": folded projections");
            }
            model.profileDispatches(false);
            int[] generated = s.generate(prompt(20, 5), 40, 0.7, 7L);
            assertEquals(folded, graph.foldedLayers(), flags + ": folded layers in generate()");
            int[] next = prompt(24, 99);
            next[0] = 2024;
            float[][] rows = s.append(next, IntStream.range(0, next.length).toArray());
            return new Run(steps, generated, rows);
        } finally {
            // the properties as they were (a suite run may set them for every test)
            flags.keySet().forEach(System::clearProperty);
            saved.forEach((key, value) -> { if (value != null) System.setProperty(key, value); });
        }
    }

    /** {@link #run} with one of DynamisMLKernels' switches set (QuantizedGemm's static fields, as its own tests set them). */
    private static Run runWithLibrary(Path file, LlamaModel.NumericMode mode, Map<String, String> flags, String field, Object value)
            throws Exception {
        Field f = QuantizedGemm.class.getDeclaredField(field);
        f.setAccessible(true);
        Object saved = f.get(null);
        f.set(null, value);
        try {
            return run(file, mode, flags, 0, 0, 0);
        } finally {
            f.set(null, saved);
        }
    }

    private static void assertSameRun(String what, Run a, Run b) {
        assertEquals(a.steps().size(), b.steps().size());
        for (int i = 0; i < a.steps().size(); i++) assertArrayEquals(a.steps().get(i), b.steps().get(i), what + ": decode step " + i);
        assertArrayEquals(a.generated(), b.generated(), what + ": generated tokens");
        for (int i = 0; i < a.nextTurn().length; i++) assertArrayEquals(a.nextTurn()[i], b.nextTurn()[i], what + ": next turn, row " + i);
    }

    @Test void foldAndFallbackAreBitIdenticalToTheSeparateDispatches() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        String fused = MetalGraph.FUSED_QKV_PROPERTY, fold = MetalGraph.FOLD_ROPE_KV_PROPERTY;
        for (var mode : LlamaModel.NumericMode.values()) {
            var stacked = run(file, mode, Map.of(fused, "true"), 0, 0, 0);
            // the stacked q|k|v on 16 layers (one fold each), q, k and v on the 16 Q6_K-v layers (three each)
            var stackedFold = run(file, mode, Map.of(fused, "true", fold, "true"), 32, 0, 16 + 3 * 16);
            assertSameRun(mode + " fold, stacked q|k|v", stacked, stackedFold);
            var fallback = run(file, mode, Map.of(fused, "true", fold, "fallback"), 0, 32, 0);
            assertSameRun(mode + " fallback, stacked q|k|v", stacked, fallback);
            var apart = run(file, mode, Map.of(fused, "false"), 0, 0, 0);   // explicit: the stacked q|k|v is the default
            var apartFold = run(file, mode, Map.of(fused, "false", fold, "true"), 32, 0, 3 * 32);
            assertSameRun(mode + " fold, q, k and v apart", apart, apartFold);
            assertSameRun(mode + " stacked against apart", stacked, apart);
            // the library refuses: every layer runs the separate dispatches though the fold is requested
            var off = runWithLibrary(file, mode, Map.of(fused, "true", fold, "true"), "foldEnabled", false);
            assertSameRun(mode + " fold requested, dynamismlkernels.fold=false", stacked, off);
            var noEntry = runWithLibrary(file, mode, Map.of(fused, "true", fold, "true"), "skinny1Mode", "false");
            assertSameRun(mode + " fold requested, no one-row entry", stacked, noEntry);
            System.out.printf("fold RoPE + KV %s: stacked (32 layers, 64 folded dispatches), apart (96) and the fallback (32 dispatches): "
                    + "%d decode steps, %d generated tokens and %d next-turn rows bit-identical to the separate dispatches; where the library "
                    + "refuses (its switch off, no one-row entry) the separate dispatches run, the same bits%n",
                    mode, stacked.steps().size(), stacked.generated().length, stacked.nextTurn().length);
        }
    }
}
