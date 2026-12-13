package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.dynamisengine.nn.gpu.primitives.PagedKvCache;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

/**
 * Phase 2a exit gate, batch invariance, checked on every row (2026-12-12). Rows of several sessions packed into one pass
 * of at most 16 rows each get the logits that session's tokens get appended one at a time, in both numeric modes.
 *
 * <p>{@link W5HardwareTest#packedBatchesOfUpToSixteenRowsEqualSoloRuns} compares only each session's last row, through
 * {@code ingestQuestions}, which returns no other logits. Here the pack goes through the graph with every row as an
 * output, and each output row runs the final norm and the vocab head on its own, as a solo row does. The prefix length
 * comes from {@code expresso.test.prefix} (default 4,000; the gate runs 4K and 32K). It isn't a multiple of the 64-token
 * page, so every fork copies the shared partial page first.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class PackedRowsHardwareTest {
    /** Session sizes per pass: 2 to 16 rows from 1 to 8 sessions. */
    private static final int[][] PACKS = {{1, 1}, {3, 5}, {7, 9}, {1, 15}, {4, 4, 4, 4}, {16}, {2, 2, 2, 2, 2, 2, 2, 2}};

    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static <T> T field(Class<?> owner, String name, Object target, Class<T> type) throws ReflectiveOperationException {
        Field f = owner.getDeclaredField(name);
        f.setAccessible(true);
        return type.cast(f.get(target));
    }

    @Test void everyPackedRowEqualsItsSessionAppendedOneTokenAtATime() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int depth = Integer.getInteger("expresso.test.prefix", 4000);
        int[] prefix = prompt(depth, 17);
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT
                    ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            int compared = 0;
            long started = System.nanoTime();
            // spare pages for the forks: each copies the partial last page, then takes pages for its rows
            try (var model = LlamaModel.open(file, depth + 1024, mode); var base = model.session()) {
                base.append(prefix);
                var graph = field(LlamaModel.class, "graph", model, MetalGraph.class);
                var shared = field(LlamaModel.Session.class, "sequence", base, PagedKvCache.Sequence.class);
                for (int[] sizes : PACKS) {
                    var questions = new int[sizes.length][];
                    var solo = new float[sizes.length][][];
                    for (int q = 0; q < sizes.length; q++) {
                        questions[q] = Arrays.copyOfRange(prompt(sizes[q] + 1, 300 + 10 * q + sizes[q]), 1, sizes[q] + 1);
                        solo[q] = new float[sizes[q]][];
                        try (var alone = base.fork(precision)) {
                            for (int i = 0; i < sizes[q]; i++) solo[q][i] = alone.append(new int[] {questions[q][i]}, 0)[0];
                        }
                    }
                    var forks = new ArrayList<PagedKvCache.Sequence>();
                    try {
                        var inputs = new ArrayList<MetalGraph.Input>();
                        int rows = 0;
                        for (int q = 0; q < sizes.length; q++) {
                            forks.add(graph.fork(shared));
                            inputs.add(new MetalGraph.Input(forks.get(q), questions[q], 0, sizes[q]));
                            rows += sizes[q];
                        }
                        // the packed path's flag, as ingestQuestions passes it
                        float[][] packed = graph.append(inputs, IntStream.range(0, rows).toArray(), false);
                        int r = 0;
                        for (int q = 0; q < sizes.length; q++) {
                            for (int i = 0; i < sizes[q]; i++, r++) {
                                assertArrayEquals(solo[q][i], packed[r], mode + ", prefix " + depth + ", pack "
                                        + Arrays.toString(sizes) + ", session " + q + ", row " + i);
                                compared++;
                            }
                        }
                    } finally {
                        for (var f : forks) f.close();
                    }
                }
                // Negative control: a 17-row pass leaves C2.2's <= 16-row route, so the comparison must see it.
                int[] control = Arrays.copyOfRange(prompt(18, 999), 1, 18);
                var soloControl = new float[control.length][];
                try (var alone = base.fork(precision)) {
                    for (int i = 0; i < control.length; i++) soloControl[i] = alone.append(new int[] {control[i]}, 0)[0];
                }
                try (var fork = graph.fork(shared)) {
                    float[][] packed = graph.append(java.util.List.of(new MetalGraph.Input(fork, control, 0, control.length)),
                            IntStream.range(0, control.length).toArray(), false);
                    int same = 0;
                    for (int i = 0; i < control.length; i++) if (Arrays.equals(soloControl[i], packed[i])) same++;
                    System.out.printf("control %s, prefix %d: a 17-row pass leaves %d of 17 rows bit-identical%n", mode, depth, same);
                    org.junit.jupiter.api.Assertions.assertTrue(same < control.length, "the 17-row control matched every row");
                }
            }
            System.out.printf("packed rows %s, prefix %d: %d of %d rows bit-identical to one-token appends (%.1f s)%n",
                    mode, depth, compared, Arrays.stream(PACKS).flatMapToInt(Arrays::stream).sum(), (System.nanoTime() - started) / 1e9);
        }
    }
}
