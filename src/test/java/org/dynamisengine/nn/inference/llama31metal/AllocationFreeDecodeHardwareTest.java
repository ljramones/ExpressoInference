package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 2b gate, allocation: a counter shows zero device allocations per steady-state decode step, through generate()
 * (device sampler) and through decode with logits read back, across page boundaries, in both numeric modes. Counted: every
 * {@code GpuDevice.allocate} by the engine and the kernel library ({@link AllocationCounter}).
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class AllocationFreeDecodeHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    @Test void steadyStateDecodeAllocatesNothing() throws Exception {
        System.setProperty(AllocationCounter.PROPERTY, "true");
        try {
            var file = Path.of(System.getProperty("nnjava.test.gguf"));
            for (var mode : LlamaModel.NumericMode.values()) {
                try (var model = LlamaModel.open(file, 4096, mode); var s = model.session()) {
                    var counter = model.allocations;
                    assertNotNull(counter, "the counter is on");
                    long atOpen = counter.total();
                    s.append(prompt(300, 3));
                    s.generate(new int[] {4000}, 4, 0.8, 7);   // warm-up: lazily created scratch, ring slots
                    counter.reset();
                    int steps = 80;   // crosses at least one 64-token page boundary in each loop
                    s.generate(new int[] {4001}, steps, 0.8, 8);
                    long generate = counter.total();
                    var generateLabels = counter.byLabel();
                    counter.reset();
                    for (int i = 0; i < steps; i++) s.append(new int[] {5000 + i}, 0);
                    long decode = counter.total();
                    var decodeLabels = counter.byLabel();
                    System.out.printf("allocations %s: %d at open; %d over %d generate() steps %s; %d over %d decode steps %s%n",
                            mode, atOpen, generate, steps, generateLabels, decode, steps, decodeLabels);
                    assertEquals(0, generate, mode + ": generate() steps allocate " + generateLabels);
                    assertEquals(0, decode, mode + ": decode steps allocate " + decodeLabels);
                }
            }
        } finally {
            System.clearProperty(AllocationCounter.PROPERTY);
        }
    }
}
