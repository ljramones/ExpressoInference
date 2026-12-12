package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 2b gate, forks (seeds restated 2026-12-11): forks without explicit seeds draw different tokens, the same explicit
 * seed gives identical output, and a fork's default seed is {@link LlamaModel#forkSeed} of its parent's and its number.
 */
class ForkSeedsHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    @Test void forkSeedsAreDerivedAndDistinct() {
        long a = LlamaModel.forkSeed(LlamaModel.DEFAULT_SEED, 1), b = LlamaModel.forkSeed(LlamaModel.DEFAULT_SEED, 2);
        assertNotEquals(a, b);
        assertEquals(a, LlamaModel.forkSeed(LlamaModel.DEFAULT_SEED, 1), "the same parent and number give the same seed");
        assertNotEquals(LlamaModel.forkSeed(a, 1), LlamaModel.forkSeed(b, 1), "different parents give different seeds");
    }

    @EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
    @Test void forksWithoutSeedsDrawDifferentlyAndAnExplicitSeedRepeats() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefix = prompt(200, 5), next = {4000};
        var precision = LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
        try (var model = LlamaModel.open(file, 4096); var base = model.session()) {
            base.append(prefix);
            assertEquals(LlamaModel.DEFAULT_SEED, base.seed());
            int[] first, second, explicitA, explicitB;
            try (var f = base.fork(precision)) {
                assertEquals(LlamaModel.forkSeed(base.seed(), 1), f.seed());
                first = f.generate(next, 24, 1.0);
            }
            try (var f = base.fork(precision)) {
                assertEquals(LlamaModel.forkSeed(base.seed(), 2), f.seed());
                second = f.generate(next, 24, 1.0);
            }
            try (var f = base.fork(precision)) { explicitA = f.generate(next, 24, 1.0, 1234L); }
            try (var f = base.fork(precision)) { explicitB = f.generate(next, 24, 1.0, 1234L); }
            System.out.println("fork seeds: first " + Arrays.toString(first) + "\n            second " + Arrays.toString(second));
            assertFalse(Arrays.equals(first, second), "forks without explicit seeds draw different tokens");
            assertArrayEquals(explicitA, explicitB, "the same explicit seed gives identical output");
        }
    }
}
