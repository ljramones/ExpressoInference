package org.dynamisengine.nn.inference.llama31metal;

import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.gpu.api.compute.GpuSubmission;

/** Scratch instrumentation: summed per-label GPU dispatch times over profiled single-token steps. */
final class DispatchProfile {
    private static final Map<String, long[]> TOTALS = new TreeMap<>();
    private static int steps;
    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            synchronized (TOTALS) {
                var out = new StringBuilder("PROFILE steps=" + steps + "\n");
                TOTALS.forEach((label, t) -> out.append(String.format("PROFILE %-48s n=%8d total_ms=%12.3f per_step_us=%10.2f%n",
                        label, t[1], t[0] / 1e6, steps == 0 ? 0 : t[0] / 1e3 / steps)));
                System.err.print(out);
            }
        }));
    }
    static void add(GpuSubmission submission) {
        synchronized (TOTALS) {
            steps++;
            for (var d : submission.dispatchTimings()) {
                String label = d.label() == null || d.label().isEmpty() ? "(unlabeled)" : d.label().replaceAll("[0-9]+", "#");
                long[] t = TOTALS.computeIfAbsent(label, k -> new long[2]);
                t[0] += d.time().toNanos(); t[1]++;
            }
        }
    }
}
