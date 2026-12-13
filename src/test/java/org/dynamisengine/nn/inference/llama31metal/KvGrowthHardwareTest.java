package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 2b gate, KV growth (amendment C, Larry 2026-12-12): logits are bit-identical across growths, in both numeric
 * modes. The same script runs on a model that reserves its capacity up front and on one that starts with pages for 256
 * tokens and grows geometrically: prefill, decode steps, a fork made before a growth and written after it, prefill and
 * 16-row passes that trigger further growths. Every output row is compared; each growth's pause is printed.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class KvGrowthHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static int[] tail(int n, long seed) { return Arrays.copyOfRange(prompt(n + 1, seed), 1, n + 1); }

    private static int[] all(int n) { return IntStream.range(0, n).toArray(); }

    /** The script: every output row, in order. */
    private static List<float[]> script(LlamaModel model, LlamaModel.PrefillPrecision precision) {
        var rows = new ArrayList<float[]>();
        try (var base = model.openSession(precision)) {
            rows.add(base.append(prompt(300, 1), 299)[0]);                       // 300 tokens: grows past 256
            for (int i = 0; i < 24; i++) rows.add(base.append(new int[] {2000 + i}, 0)[0]);
            try (var fork = base.fork(precision)) {                               // shares base's partial page
                rows.addAll(List.of(base.append(tail(600, 2), 599)));             // ~924 tokens: grows again
                rows.addAll(List.of(fork.append(tail(16, 3), all(16))));          // the fork, written after the growth
                rows.addAll(List.of(base.append(tail(16, 4), all(16))));
                rows.addAll(List.of(fork.append(tail(1200, 5), 1199)));          // grows again
                for (int i = 0; i < 8; i++) rows.add(fork.append(new int[] {3000 + i}, 0)[0]);
            }
            rows.addAll(List.of(base.append(tail(64, 6), all(64))));
        }
        return rows;
    }

    @Test void logitsAreBitIdenticalAcrossGrowthsInBothModes() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT
                    ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            List<float[]> reserved, grown;
            List<LlamaModel.KvGrowth> growths;
            try (var model = LlamaModel.open(file, 8192, mode)) {
                reserved = script(model, precision);
                assertTrue(model.kvGrowths().isEmpty(), "reserving up front never grows");
            }
            try (var model = LlamaModel.openGrowing(file, 8192, 256, mode)) {
                grown = script(model, precision);
                growths = model.kvGrowths();
            }
            assertTrue(growths.size() >= 3, "the script grows the pools at least three times: " + growths);
            for (int i = 1; i < growths.size(); i++) assertEquals(growths.get(i - 1).toPages(), growths.get(i).fromPages());
            assertEquals(reserved.size(), grown.size());
            for (int i = 0; i < reserved.size(); i++) assertArrayEquals(reserved.get(i), grown.get(i), mode + ": output row " + i);
            var pauses = new StringBuilder();
            for (var g : growths) pauses.append(String.format(" %d->%d pages %.1f ms;", g.fromPages(), g.toPages(), g.pauseNs() / 1e6));
            System.out.printf("kv growth %s: %d output rows bit-identical to the reserved model across %d growths:%s%n",
                    mode, grown.size(), growths.size(), pauses);
        }
    }
}
