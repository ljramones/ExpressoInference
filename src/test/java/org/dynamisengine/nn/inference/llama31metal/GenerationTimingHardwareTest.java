package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3a (the maintainer, 2026-12-13): generate() reports its own GPU time per drawn token, and a profiled generate()
 * reports every step's dispatches with the vocab head and the final norm under their own labels. Profiling and labels
 * change no token: the same seed draws the same tokens with profiling on and off.
 */
class GenerationTimingHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    @Test void theOldConstructorHasNoStepTimes() {
        var t = new LlamaModel.GenerationTiming(5, new long[] {1, 2});
        assertEquals(0, t.stepGpuNs().length);
        assertTrue(t.stepDispatches().isEmpty());
    }

    @EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
    @Test void generateReportsGpuTimePerTokenAndLabelsTheHead() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefix = prompt(300, 7);
        int n = 12;
        try (var model = LlamaModel.open(file, 4096); var s = model.session()) {
            int[] plain = s.generate(prefix, n, 0.7, 42L);
            var timing = s.lastGeneration();
            assertEquals(plain.length, timing.stepGpuNs().length, "one GPU time per drawn token");
            for (long g : timing.stepGpuNs()) assertTrue(g > 0, "GPU time from the device's timestamps");
            assertTrue(timing.stepDispatches().isEmpty(), "no dispatch times unless profiling");

            s.truncate(0);
            model.profileDispatches(true);
            int[] profiled = s.generate(prefix, n, 0.7, 42L);
            model.profileDispatches(false);
            assertArrayEquals(plain, profiled, "profiling and labels change no token");
            var steps = s.lastGeneration().stepDispatches();
            assertEquals(profiled.length, steps.size(), "one dispatch list per drawn token");
            for (var step : steps) {
                long head = step.stream().filter(d -> d.label().startsWith("head/")).count();
                long finalNorm = step.stream().filter(d -> d.label().startsWith("final-norm/")).count();
                assertEquals(1, head, "one vocab head dispatch per drawing step, under its own label: " + step);
                assertEquals(1, finalNorm, "one final norm per drawing step, under its own label");
            }
            System.out.printf("generate() timing: %d tokens, GPU per step %s ms; head %s us%n", profiled.length,
                    java.util.Arrays.stream(timing.stepGpuNs()).mapToObj(g -> String.format("%.2f", g / 1e6)).toList(),
                    steps.getLast().stream().filter(d -> d.label().startsWith("head/")).map(d -> d.label() + " " + d.gpuNs() / 1000).toList());
        }
    }
}
