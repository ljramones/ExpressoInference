package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 4 gate, speculation on == off, bit-identical, on Phase 3's engine: prompt-lookup speculation gives the tokens of
 * plain generation (same prompt, temperature and seed; plain generation pipelined, as by default), the same session
 * length and KV pages, and the same KV (the logits of a following append are identical). Speculation runs with decode
 * pipelining on (its one-row steps go ahead while the drafter has nothing) and off. Cases: both numeric modes, 4K- and
 * 32K-scale prefixes, prompts whose lookup hits (repetitive text: drafts accepted) and misses (random text), greedy and
 * T = 0.8; then stop tokens (where a stop is an accepted draft, the pass's KV is cut after it) and an admission made
 * before generating (its pages stay admitted after the verify passes' rollbacks); and, untimed, that where the drafter
 * finds nothing the steps are plain generation's pipelined steps (the no-match speed gate's premise). Not a timing test:
 * Phase 4's speed gates need a benchmark and pinned corpora.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class SpeculationHardwareTest {
    private static final int NEW_TOKENS = 64;
    private static final long SEED = 99L;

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

    private static LlamaModel.PrefillPrecision precision(LlamaModel.NumericMode mode) {
        return mode == LlamaModel.NumericMode.FAST_EXACT ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
    }

    /** A question after the prefix: from the repetitive text (lookup hit) or random (miss), without the leading BOS. */
    private static int[] question(int[] prefix, boolean hit) {
        int depth = prefix.length;
        int[] question = hit ? Arrays.copyOfRange(prefix, depth - 30, depth - 18) : random(13, 23);
        return Arrays.copyOfRange(question, 1, question.length);
    }

    /** One request's outcome: tokens, session length, KV pages in use, the next append's logits, speculation's counters. */
    private record Turn(int[] tokens, int length, int usedPages, float[] next, Speculation.Stats stats, int ahead) {}

    /** One request in a fresh fork of {@code base}: plain when {@code spec} is null, else speculative; then one more append. */
    private static Turn turn(LlamaModel model, LlamaModel.Session base, LlamaModel.PrefillPrecision precision, boolean pipelined,
                             Speculation spec, int admit, int[] question, double temperature, int... stops) {
        model.pipelineGenerate(pipelined);
        assertEquals(pipelined, model.pipelinesGenerate());
        try (var s = base.fork(precision)) {
            if (admit > 0) s.admit(admit);
            int[] tokens = spec == null ? s.generate(question, NEW_TOKENS, temperature, SEED, stops)
                    : s.generate(question, NEW_TOKENS, temperature, SEED, spec, stops);
            var stats = spec == null ? null : s.lastSpeculation();
            int ahead = s.stepsSubmittedAhead();
            int length = s.position(), used = model.kvUsage().usedPages();
            float[] next = s.append(new int[] {4242}, 0)[0];
            return new Turn(tokens, length, used, next, stats, ahead);
        } finally {
            model.pipelineGenerate(true);
        }
    }

    private static void assertSameTurn(String what, Turn plain, Turn spec) {
        assertArrayEquals(plain.tokens(), spec.tokens(), what + ": tokens");
        assertEquals(plain.length(), spec.length(), what + ": session length");
        assertEquals(plain.usedPages(), spec.usedPages(), what + ": KV pages in use");
        assertArrayEquals(plain.next(), spec.next(), what + ": the next append's logits (same KV)");
    }

    private static void report(String what, Turn spec) {
        var st = spec.stats();
        System.out.printf("speculation %s: %d tokens identical; %d verify passes, %d drafted, %d accepted; %d one-row steps ahead%n",
                what, spec.tokens().length, st.verifyPasses(), st.drafted(), st.accepted(), spec.ahead());
    }

    @Test void speculationOnEqualsOffBitForBit() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = precision(mode);
            for (int depth : new int[] {4000, 32000}) {
                try (var model = LlamaModel.open(file, depth + 4 * (NEW_TOKENS + 64), mode)) {
                    for (boolean hit : new boolean[] {true, false}) {
                        int[] prefix = hit ? repetitive(depth, 21) : random(depth, 22);
                        int[] question = question(prefix, hit);
                        try (var base = model.openSession(precision)) {
                            base.append(prefix);
                            for (double temperature : new double[] {0.0, 0.8}) {
                                var plain = turn(model, base, precision, true, null, 0, question, temperature);
                                for (boolean pipelined : new boolean[] {true, false}) {
                                    var spec = turn(model, base, precision, pipelined, Speculation.promptLookup(), 0, question, temperature);
                                    String what = mode + ", depth " + depth + (hit ? ", lookup hit" : ", lookup miss") + ", T " + temperature
                                            + (pipelined ? ", pipelined" : ", unpipelined");
                                    assertSameTurn(what, plain, spec);
                                    report(what, spec);
                                    if (hit && temperature == 0)
                                        assertTrue(spec.stats().accepted() > 0, what + ": the repetitive prompt's drafts are accepted");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * Untimed, for the no-match speed gate: where the drafter finds nothing (8-token n-grams only, random text), speculation
     * makes no verify pass and its steps are plain generation's pipelined one-row steps, as many going ahead.
     */
    @Test void noMatchStepsArePlainPipelinedSteps() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        var eightGrams = new Speculation(Speculation.MAX_DRAFT, 8, 8);
        int depth = 4000, withoutPasses = 0;
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = precision(mode);
            try (var model = LlamaModel.open(file, depth + 4 * (NEW_TOKENS + 64), mode)) {
                int[] prefix = random(depth, 41);
                int[] question = question(prefix, false);
                try (var base = model.openSession(precision)) {
                    base.append(prefix);
                    for (double temperature : new double[] {0.0, 0.8}) {
                        var plain = turn(model, base, precision, true, null, 0, question, temperature);
                        var spec = turn(model, base, precision, true, eightGrams, 0, question, temperature);
                        String what = mode + ", T " + temperature + ", no match";
                        assertSameTurn(what, plain, spec);
                        report(what, spec);
                        if (spec.stats().verifyPasses() == 0) {
                            withoutPasses++;
                            assertEquals(plain.ahead(), spec.ahead(), what + ": one-row steps submitted ahead");
                        }
                    }
                }
            }
        }
        assertTrue(withoutPasses > 0, "a generation where the drafter found nothing");
    }

    @Test void stopsAndAnAdmissionEndWherePlainGenerationEnds() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int depth = 4000, admit = 12 + NEW_TOKENS + 3 * 64;   // past the generation's end, by more than a page
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = precision(mode);
            try (var model = LlamaModel.open(file, depth + 4 * (NEW_TOKENS + 64) + admit, mode)) {
                int[] prefix = repetitive(depth, 31);
                int[] question = question(prefix, true);
                try (var base = model.openSession(precision)) {
                    base.append(prefix);
                    for (double temperature : new double[] {0.0, 0.8}) {
                        int[] free = turn(model, base, precision, true, null, 0, question, temperature).tokens();
                        // stops: the last two tokens that first occur where they stand (the repetitive text's later tokens are
                        // mostly accepted drafts, so a stop there ends the generation inside a verify pass)
                        int[] firsts = IntStream.range(0, free.length)
                                .filter(j -> IntStream.range(0, j).noneMatch(i -> free[i] == free[j])).toArray();
                        assertTrue(firsts.length >= 2, "two tokens that first occur where they stand");
                        for (int j : Arrays.copyOfRange(firsts, firsts.length - 2, firsts.length)) {
                            var plain = turn(model, base, precision, true, null, 0, question, temperature, free[j]);
                            assertEquals(j + 1, plain.tokens().length, "plain generation stopped at token " + j);
                            for (boolean pipelined : new boolean[] {true, false}) {
                                String what = mode + ", T " + temperature + ", stop at token " + j + (pipelined ? ", pipelined" : ", unpipelined");
                                var spec = turn(model, base, precision, pipelined, Speculation.promptLookup(), 0, question, temperature, free[j]);
                                assertSameTurn(what, plain, spec);
                                report(what, spec);
                            }
                        }
                        var plain = turn(model, base, precision, true, null, admit, question, temperature);
                        var spec = turn(model, base, precision, true, Speculation.promptLookup(), admit, question, temperature);
                        String what = mode + ", T " + temperature + ", admitted " + admit + " tokens first";
                        assertSameTurn(what, plain, spec);
                        report(what, spec);
                        if (temperature == 0) assertTrue(spec.stats().accepted() > 0, what + ": drafts accepted");
                    }
                }
            }
        }
    }
}
