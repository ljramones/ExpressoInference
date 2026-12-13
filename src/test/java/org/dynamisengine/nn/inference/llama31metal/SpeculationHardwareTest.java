package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 4 gate, speculation on == off, bit-identical: prompt-lookup speculation gives the tokens of plain generation
 * (same prompt, temperature and seed), and leaves the same KV (the logits of a following append are identical), in both
 * numeric modes, after 4K- and 32K-scale prefixes, with prompts whose lookup hits (repetitive text: drafts accepted)
 * and misses (random text). Greedy and T = 0.8.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class SpeculationHardwareTest {
    private static int[] random(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    /** A short phrase repeated: prompt lookup finds it, and a model continuing it tends to repeat it. */
    private static int[] repetitive(int n, long seed) {
        int[] phrase = Arrays.copyOfRange(random(25, seed), 1, 25);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = phrase[(i - 1) % phrase.length];
        return ids;
    }

    @Test void speculationOnEqualsOffBitForBit() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int newTokens = 64;
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT
                    ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            for (int depth : new int[] {4000, 32000}) {
                try (var model = LlamaModel.open(file, depth + 4 * (newTokens + 64), mode)) {
                    for (boolean hit : new boolean[] {true, false}) {
                        int[] prefix = hit ? repetitive(depth, 21) : random(depth, 22);
                        int[] question = hit ? Arrays.copyOfRange(prefix, depth - 30, depth - 18) : random(13, 23);
                        question = Arrays.copyOfRange(question, 1, question.length);
                        try (var base = model.openSession(precision)) {
                            base.append(prefix);
                            for (double temperature : new double[] {0.0, 0.8}) {
                                int[] plain, spec;
                                float[] plainNext, specNext;
                                Speculation.Stats stats;
                                try (var off = base.fork(precision)) {
                                    plain = off.generate(question, newTokens, temperature, 99L);
                                    plainNext = off.append(new int[] {4242}, 0)[0];
                                }
                                try (var on = base.fork(precision)) {
                                    spec = on.generate(question, newTokens, temperature, 99L, Speculation.promptLookup());
                                    stats = on.lastSpeculation();
                                    specNext = on.append(new int[] {4242}, 0)[0];
                                }
                                String what = mode + ", depth " + depth + (hit ? ", lookup hit" : ", lookup miss") + ", T " + temperature;
                                assertArrayEquals(plain, spec, what + ": tokens");
                                assertArrayEquals(plainNext, specNext, what + ": the next append's logits (same KV)");
                                System.out.printf("speculation %s: %d tokens identical; %d verify passes, %d drafted, %d accepted%n",
                                        what, spec.length, stats.verifyPasses(), stats.drafted(), stats.accepted());
                                if (hit && temperature == 0) assertTrue(stats.accepted() > 0, what + ": the repetitive prompt's drafts are accepted");
                            }
                        }
                    }
                }
            }
        }
    }
}
