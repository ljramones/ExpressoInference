package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3, eager pipelines: no decode step creates a pipeline. In a fresh model per case, the qualification's request
 * (generate() over the whole raw prompt from an empty session, greedy, 128 tokens), then 128 more single-row steps with
 * the logits read back; at 4K and 32K keys, in both numeric modes, under the default flags and the Phase 3 decode flags.
 * Counted: every {@code GpuDevice.pipeline} the engine and the kernel libraries make ({@link AllocationCounter}), each
 * attributed to the pass whose encoder was open: the prompt's passes (the last one draws token 0) may create pipelines,
 * the single-row steps after them may not.
 * <p>
 * {@code -Dexpresso.test.eager.depths} (default {@code 4096,32768}) picks the depths. Beyond 4K only the first two flag
 * sets run (32K prefill is long, and the key count's NSG class is the same as at 4K).
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class EagerPipelinesHardwareTest {
    static final int STEPS = 128;

    /** The flag sets: the defaults (the stacked q|k|v on since 2026-12-14), the integration's "everything on", the fold apart, the
     * fallback, ladder B's two, and the old default (q, k and v apart). */
    static final List<Map<String, String>> FLAGS = List.of(
            Map.of(),
            Map.of("expresso.fusedQkv", "true", "expresso.foldRopeKv", "true"),
            Map.of("expresso.fusedQkv", "false", "expresso.foldRopeKv", "true"),
            Map.of("expresso.fusedQkv", "false", "expresso.foldRopeKv", "fallback"),
            Map.of("expresso.qkvSingle", "q6v", "expresso.fusedQkv", "true"),
            Map.of("expresso.qkvNorm", "true"),
            Map.of("expresso.fusedQkv", "false"));   // the pre-2026-12-14 default (q, k and v apart)

    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    @Test void decodeStepsCreateNoPipeline() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] depths = Arrays.stream(System.getProperty("expresso.test.eager.depths", "4096,32768").split(","))
                .mapToInt(t -> Integer.parseInt(t.trim())).toArray();
        var failures = new ArrayList<String>();
        int cases = 0;
        System.setProperty(AllocationCounter.PROPERTY, "true");
        try {
            for (int depth : depths) {
                var flagSets = depth > 4096 ? FLAGS.subList(0, 2) : FLAGS;
                for (var flags : flagSets) {
                    for (var mode : LlamaModel.NumericMode.values()) {
                        var saved = new java.util.HashMap<String, String>();
                        flags.forEach((k, v) -> saved.put(k, System.setProperty(k, v)));
                        String name = depth + " keys, " + mode + ", flags " + flags;
                        try (var model = LlamaModel.open(file, depth + 2 * STEPS, mode); var s = model.session()) {
                            var counter = model.allocations;
                            assertNotNull(counter, "the counter is on");
                            var atOpen = counter.pipelines();
                            counter.reset();
                            int[] tokens = s.generate(prompt(depth, 11), STEPS, 0.0, 18000L);
                            // one encoder per pass: the prompt's passes of 512 rows, then one per single-row step
                            int passes = Math.ceilDiv(depth, MetalGraph.BATCH);
                            long encoders = counter.encoders();
                            var request = counter.pipelines();
                            var inDecode = request.stream().filter(c -> c.encodersBefore() > passes).toList();
                            counter.reset();
                            for (int i = 0; i < STEPS; i++) s.append(new int[] {5000 + i}, 0);
                            var appended = counter.pipelines();
                            long appendEncoders = counter.encoders();
                            double openMs = atOpen.stream().mapToLong(AllocationCounter.Creation::nanos).sum() / 1e6;
                            double prefillMs = request.stream().filter(c -> c.encodersBefore() <= passes)
                                    .mapToLong(AllocationCounter.Creation::nanos).sum() / 1e6;
                            System.out.printf("eager pipelines, %s: %d created at open (%.1f ms), %d in the prompt's %d passes (%.1f ms), "
                                    + "%d in the request's %d single-row steps %s, %d in %d decode appends %s; %d tokens%n",
                                    name, atOpen.size(), openMs, request.size() - inDecode.size(), passes, prefillMs, inDecode.size(),
                                    encoders - passes, inDecode, appended.size(), STEPS, appended, tokens.length);
                            cases++;
                            // the attribution holds only if each pass opened exactly one encoder (fails closed)
                            if (encoders != passes + tokens.length)
                                failures.add(name + ": " + encoders + " encoders for " + passes + " passes and " + tokens.length + " steps");
                            if (appendEncoders != STEPS) failures.add(name + ": " + appendEncoders + " encoders for " + STEPS + " appends");
                            if (tokens.length < 2) failures.add(name + ": " + tokens.length + " tokens: too few decode steps to judge");
                            if (!inDecode.isEmpty()) failures.add(name + ": the request's single-row steps created " + inDecode);
                            if (!appended.isEmpty()) failures.add(name + ": the decode appends created " + appended);
                        } finally {
                            saved.forEach((k, v) -> { if (v == null) System.clearProperty(k); else System.setProperty(k, v); });
                        }
                    }
                }
            }
        } finally {
            System.clearProperty(AllocationCounter.PROPERTY);
        }
        assertTrue(cases > 0, "no case ran");
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }
}
