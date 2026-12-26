import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * Phase 2b 16K probe (Larry, 2026-12-13 10:05): where do the overnight sweep's slow-step bursts start, and is the canary
 * slow during them? Bench-only; it runs on the frozen p3-2b arm's engine jar (no engine rebuild).
 *
 * Same setup as BenchRun (default mode, FP16-reconstruction prefill, the same warm-ups), then:
 *   1. PLAIN decode cycles of 128 teacher-forced tokens from DEPTH, unprofiled: BenchRun's decode, where the bursts appeared;
 *   2. MIXED cycles, the same tokens, profiling every odd step: the canary (qgemm.skinny.q#k.down) and every kernel's time
 *      during a burst, next to the unprofiled steps around it;
 *   3. GEN generate() cycles (one untimed first), each token's gap with its key count.
 * Every step records its key count: a decode step for position p attends p + 1 keys.
 *
 * Writes steps.csv (cycle, kind, position, keys, profiled, t_ms, wall_ns, gpu_ns, canary_ns, profiled_sum_ns),
 * kernels.csv (per profiled step and kernel label), generation.csv (cycle, index, keys, gap_ns) and summary.json.
 *
 * BurstProbe GGUF TOKENS.csv DEPTH OUT PLAIN-CYCLES MIXED-CYCLES GEN-CYCLES
 */
public final class BurstProbe {
    private static final int DECODE = 128;
    private static final String CANARY = "qgemm.skinny.q#k.down";

    public static void main(String[] args) throws Exception {
        if (args.length != 7) throw new IllegalArgumentException("GGUF TOKENS.csv DEPTH OUT PLAIN-CYCLES MIXED-CYCLES GEN-CYCLES");
        Path gguf = Path.of(args[0]);
        int depth = Integer.parseInt(args[2]);
        Path out = Files.createDirectories(Path.of(args[3]));
        int plain = Integer.parseInt(args[4]), mixed = Integer.parseInt(args[5]), gen = Integer.parseInt(args[6]);
        int[] ids = tokens(Path.of(args[1]), depth + DECODE);
        long t0 = System.nanoTime();
        var summary = new TreeMap<String, Object>();
        summary.put("depth", depth);
        try (var model = LlamaModel.open(gguf, depth + DECODE, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
             var session = model.session()) {
            session.prefill(Arrays.copyOf(ids, Math.min(depth, 512)));
            session.decode(ids[Math.min(depth, 512)]);
            session.truncate(0);
            long p = System.nanoTime();
            session.prefill(Arrays.copyOf(ids, depth));
            summary.put("prompt_ms", (System.nanoTime() - p) / 1e6);
            for (int i = 0; i < DECODE; i++) session.decode(ids[depth + i]);   // BenchRun's untimed decode warm-up

            try (var steps = Files.newBufferedWriter(out.resolve("steps.csv"));
                 var kernels = Files.newBufferedWriter(out.resolve("kernels.csv"))) {
                steps.write("cycle,kind,position,keys,profiled,t_ms,wall_ns,gpu_ns,canary_ns,profiled_sum_ns\n");
                kernels.write("cycle,position,label,ns\n");
                for (int c = 0; c < plain + mixed; c++) {
                    boolean mixedCycle = c >= plain;
                    session.truncate(depth);
                    for (int i = 0; i < DECODE; i++) {
                        boolean profiled = mixedCycle && i % 2 == 1;
                        model.profileDispatches(profiled);
                        int position = depth + i;
                        long t = System.nanoTime();
                        session.decode(ids[position]);
                        long wall = System.nanoTime() - t;
                        var step = model.lastStep();
                        long canary = 0, sum = 0;
                        var per = new TreeMap<String, Long>();
                        for (var d : step.dispatches()) {
                            String label = d.label().replaceAll("[0-9]+", "#");
                            per.merge(label, d.gpuNs(), Long::sum);
                            sum += d.gpuNs();
                            if (label.equals(CANARY)) canary += d.gpuNs();
                        }
                        steps.write(String.format(Locale.ROOT, "%d,%s,%d,%d,%d,%.1f,%d,%d,%d,%d%n", c + 1, mixedCycle ? "mixed" : "plain",
                                position, position + 1, profiled ? 1 : 0, (t - t0) / 1e6, wall, step.gpuNs(), canary, sum));
                        for (Map.Entry<String, Long> e : per.entrySet())
                            kernels.write((c + 1) + "," + position + "," + e.getKey() + "," + e.getValue() + "\n");
                    }
                }
                model.profileDispatches(false);
            }

            if (gen > 0) {
                session.truncate(depth - 1);
                session.generate(new int[] {ids[depth - 1]}, DECODE, 0.7, 16999L);
                try (var g = Files.newBufferedWriter(out.resolve("generation.csv"))) {
                    // gap j is the step that appends the j-th drawn token at position depth + j: depth + j + 1 keys
                    g.write("cycle,index,keys,t_ms,gap_ns\n");
                    for (int c = 0; c < gen; c++) {
                        session.truncate(depth - 1);
                        long began = System.nanoTime();
                        session.generate(new int[] {ids[depth - 1]}, DECODE, 0.7, 17000L + c);
                        var timing = session.lastGeneration();
                        long[] gaps = timing.interTokenNs();
                        long at = began - t0 + timing.timeToFirstTokenNs();
                        for (int j = 0; j < gaps.length; j++) {
                            at += gaps[j];
                            g.write(String.format(Locale.ROOT, "%d,%d,%d,%.1f,%d%n", c + 1, j, depth + j + 1, at / 1e6, gaps[j]));
                        }
                    }
                }
            }
        }
        summary.put("wall_s", (System.nanoTime() - t0) / 1e9);
        var sb = new StringBuilder("{");
        for (var e : summary.entrySet()) sb.append(sb.length() > 1 ? ", " : "").append('"').append(e.getKey()).append("\": ").append(e.getValue());
        Files.writeString(out.resolve("summary.json"), sb.append("}\n").toString());
        System.out.println("PROBE_COMPLETE");
    }

    private static int[] tokens(Path csv, int needed) throws Exception {
        var lines = Files.readAllLines(csv);
        if (!lines.getFirst().equals("position,input_token") || lines.size() - 1 < needed)
            throw new IllegalArgumentException("token inventory needs " + needed + " rows");
        int[] ids = new int[needed];
        for (int i = 0; i < needed; i++) {
            var f = lines.get(i + 1).split(",");
            if (Integer.parseInt(f[0]) != i) throw new IllegalArgumentException("token position " + i);
            ids[i] = Integer.parseInt(f[1]);
        }
        return ids;
    }
}
