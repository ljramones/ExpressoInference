package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 2b gate, forks (Larry, 2026-12-11): a fork's logits equal an unforked session's, bit for bit, in both numeric
 * modes, at C2.4 and C2.5 lengths. Prefixes of 300, 2,040 and 4,090 tokens (partial pages, so the fork copies the shared
 * page on its first write); appends of 16 rows (C2.4 decode attention, crossing the 2,048- and 4,096-key partition
 * steps from the last two prefixes) and 64 rows (prefill form: C2.5 in default mode, the portable flash in fast exact).
 * Every output row is compared.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class ForkGateHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    @Test void forkedEqualsUnforkedAtC24AndC25Lengths() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefixes = {300, 2040, 4090};
        int[] appends = {16, 64};
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT
                    ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            int rows = 0;
            try (var model = LlamaModel.open(file, 16384, mode)) {
                for (int p : prefixes) {
                    int[] prefix = prompt(p, 1000 + p);
                    try (var base = model.openSession(precision)) {
                        base.append(prefix);
                        for (int n : appends) {
                            int[] tail = Arrays.copyOfRange(prompt(n + 1, 2000 + p + n), 1, n + 1);
                            int[] all = IntStream.range(0, n).toArray();
                            float[][] forked, unforked;
                            try (var f = base.fork(precision)) { forked = f.append(tail, all); }
                            try (var u = model.openSession(precision)) {
                                u.append(prefix);
                                unforked = u.append(tail, all);
                            }
                            for (int i = 0; i < n; i++)
                                assertArrayEquals(unforked[i], forked[i], mode + ", prefix " + p + ", append " + n + ", row " + i);
                            rows += n;
                        }
                    }
                }
            }
            System.out.printf("fork gate %s: %d rows bit-identical, forked vs unforked (prefixes %s, appends %s)%n",
                    mode, rows, Arrays.toString(prefixes), Arrays.toString(appends));
        }
    }
}
