package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 4 regression (the maintainer, 2026-12-15): an admission (Phase 2b) stays valid across the rollback of a verify
 * pass's rejected drafts. The Phase 4 groundwork rolled back with a plain truncate, which also releases every page past
 * the cut, admitted pages among them: after a speculative generation the session held fewer pages than plain generation
 * leaves, and an append within the admitted length could be refused once other sessions took the pool's free pages.
 * Here a session admits past its generation's end by more than a page, generates speculatively, and must then hold the
 * pages plain generation holds, and append up to its admitted length with every other page of the pool taken.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class SpeculationAdmissionHardwareTest {
    private static final int PAGE = 64, PREFIX = 1000, NEW_TOKENS = 64, CAPACITY = 2048;
    private static final long SEED = 99L;
    private static final LlamaModel.PrefillPrecision PRECISION = LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;

    private static int[] random(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    /** A short phrase repeated: prompt lookup finds it. */
    private static int[] repetitive(int n, long seed) {
        int[] phrase = Arrays.copyOfRange(random(25, seed), 1, 25);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = phrase[(i - 1) % phrase.length];
        return ids;
    }

    @Test void anAdmissionSurvivesTheRollbackOfRejectedDrafts() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int rejectedCases = 0;
        try (var model = LlamaModel.open(file, CAPACITY, LlamaModel.NumericMode.DEFAULT)) {
            // random text first (lookups that hit by chance: drafts mostly rejected), then the repetitive text
            for (boolean repetitive : new boolean[] {false, true}) {
                int[] prefix = repetitive ? repetitive(PREFIX, 21) : random(PREFIX, 22);
                int[] question = repetitive ? Arrays.copyOfRange(prefix, PREFIX - 29, PREFIX - 18) : Arrays.copyOfRange(random(12, 23), 1, 12);
                int admit = question.length + NEW_TOKENS + 3 * PAGE;   // past the generation's end by more than a page
                try (var base = model.openSession(PRECISION)) {
                    base.append(prefix);
                    for (double temperature : new double[] {0.8, 0.0}) {
                        String what = (repetitive ? "repetitive" : "random") + " text, T " + temperature;
                        int[] plain;
                        int plainPages;
                        try (var s = base.fork(PRECISION)) {
                            s.admit(admit);
                            plain = s.generate(question, NEW_TOKENS, temperature, SEED);
                            plainPages = model.kvUsage().usedPages();
                        }
                        try (var s = base.fork(PRECISION)) {
                            int admittedEnd = s.position() + admit;
                            s.admit(admit);
                            int[] spec = s.generate(question, NEW_TOKENS, temperature, SEED, Speculation.promptLookup());
                            var st = s.lastSpeculation();
                            String counts = what + " (" + st.verifyPasses() + " verify passes, " + st.drafted() + " drafted, "
                                    + st.accepted() + " accepted)";
                            System.out.printf("speculation with an admission, %s: %d tokens, %d KV pages in use (plain %d)%n",
                                    counts, spec.length, model.kvUsage().usedPages(), plainPages);
                            if (st.verifyPasses() == 0) continue;   // no rollback: nothing to check here
                            if (st.drafted() > st.accepted()) rejectedCases++;
                            // the defect: the rollback released admitted pages
                            assertEquals(plainPages, model.kvUsage().usedPages(),
                                    counts + ": KV pages in use after speculative generation with an admission (plain generation's count)");
                            // and so the admission no longer held: with every other page taken, append up to the admitted length
                            try (var other = model.openSession(PRECISION)) {
                                var usage = model.kvUsage();
                                other.admit((usage.poolPages() - usage.usedPages()) * PAGE);
                                int[] rest = Arrays.copyOfRange(random(admittedEnd - s.position() + 1, 24), 1, admittedEnd - s.position() + 1);
                                assertDoesNotThrow(() -> s.append(rest), counts + ": an append up to the admitted length, the pool otherwise full");
                            }
                            assertArrayEquals(plain, spec, counts + ": tokens");
                        }
                    }
                }
            }
        }
        assertTrue(rejectedCases > 0, "a speculative generation that rolled back rejected drafts");
    }
}
