import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * One benchmark run at one depth through the public API, in a fresh JVM: load, an untimed warm-up (a short prompt
 * before the timed prompt, and one full decode cycle at this depth after it), prompt processing from an empty context, teacher-forced decode cycles from the
 * resident prefix, sampled generation cycles, and optionally one profiled decode cycle. Writes summary.json, steps.csv, generation.csv, logits at the probe positions and, when
 * profiled, dispatch-profile.csv. PRECISION is direct (FP16-reconstructed prefill passes of 17-512 rows: the API default
 * since 0.2.0, as the accuracy gates use) or packed (the fixed-order packed projections, fast exact mode's prompt path);
 * it changes prompt processing only. Usage:
 * BenchRun GGUF TOKENS.csv DEPTH DECODE-TOKENS CYCLES GENERATION-CYCLES PRECISION OUTPUT [profile]
 */
public final class BenchRun {
    public static void main(String[] args) throws Exception {
        if (args.length < 8 || args.length > 9 || (args.length == 9 && !args[8].equals("profile")))
            throw new IllegalArgumentException("GGUF TOKENS.csv DEPTH DECODE-TOKENS CYCLES GENERATION-CYCLES packed|direct OUTPUT [profile]");
        Path gguf = Path.of(args[0]);
        int depth = Integer.parseInt(args[2]), decode = Integer.parseInt(args[3]);
        int cycles = Integer.parseInt(args[4]), generationCycles = Integer.parseInt(args[5]);
        var precision = switch (args[6]) {
            case "direct" -> LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            case "packed" -> LlamaModel.PrefillPrecision.PACKED;
            default -> throw new IllegalArgumentException("precision must be packed or direct");
        };
        Path out = Files.createDirectories(Path.of(args[7]));
        boolean profile = args.length == 9;
        // Phase 2a W3 (Larry, 2026-12-10): -Dbench.appends=17,32,... times engine appends of that many rows over the prefix.
        String appendList = System.getProperty("bench.appends", "");
        int[] appendRows = appendList.isEmpty() ? new int[0] : Arrays.stream(appendList.split(",")).mapToInt(a -> Integer.parseInt(a.trim())).toArray();
        int extra = Math.max(decode, Arrays.stream(appendRows).max().orElse(0));
        int[] ids = tokens(Path.of(args[1]), depth + decode);
        if (ids.length < depth + extra) {
            // Appends longer than the inventory's tokens past the depth reuse its first tokens: an append's time doesn't
            // depend on which token ids it carries, and the prompt and decode tokens are unchanged.
            int[] grown = Arrays.copyOf(ids, depth + extra);
            for (int i = ids.length; i < grown.length; i++) grown[i] = ids[i - ids.length];
            ids = grown;
        }
        if (depth < 1 || decode < 1 || cycles < 1 || generationCycles < 0) throw new IllegalArgumentException("counts");
        var summary = new LinkedHashMap<String, Object>();
        summary.put("depth", depth);
        summary.put("decode_tokens", decode);
        summary.put("prefill_precision", args[6]);
        summary.put("attention", System.getProperty("expresso.attention", "default"));   // C2.4 by default since W5 (MetalGraph)
        summary.put("prefill", System.getProperty("expresso.prefill", "default"));   // C2.5 by default since W5 (MetalGraph)
        long opening = System.nanoTime();
        try (var model = LlamaModel.open(gguf, depth + extra, precision)) {
            var load = model.loadTimes();
            summary.put("load", Map.of("total_ms", ms(load.totalReadyNs()), "repack_ms", ms(load.matrixRepackNs()),
                    "upload_ms", ms(load.uploadAndWaitNs()), "open_validate_ms", ms(load.ggufOpenAndValidationNs()),
                    "wall_ms", ms(System.nanoTime() - opening)));
            try (var session = model.session()) {
                int[] prefix = Arrays.copyOf(ids, depth);
                // Untimed warm-up: compile the prefill and short-decode pipelines before the timed prompt.
                long warming = System.nanoTime();
                session.prefill(Arrays.copyOf(ids, Math.min(depth, 512)));
                session.decode(ids[Math.min(depth, 512)]);
                session.truncate(0);
                long start = System.nanoTime();
                float[] last = session.prefill(prefix);
                long prefillNs = System.nanoTime() - start;
                summary.put("prompt", Map.of("tokens", depth, "wall_ms", ms(prefillNs), "tok_s", depth * 1e9 / prefillNs));
                var probes = new TreeMap<Integer, String>();
                probes.put(depth - 1, dump(out, depth - 1, last));
                // Untimed decode warm-up at this depth: one full cycle, which compiles the decode kernel for this key
                // count and lets the GPU clock ramp up after the cool-down (an 8-token warm-up left the first timed
                // cycle up to 7% slow at shallow depths).
                long warmingDecode = System.nanoTime();
                for (int i = 0; i < decode; i++) session.decode(ids[depth + i]);
                summary.put("warmup_ms", ms(System.nanoTime() - warmingDecode + (start - warming)));

                // Engine appends: one forward pass of k rows over the resident prefix (rows of 17+ take the prefill
                // attention path), truncated back each time; one untimed append per size, then the median of
                // -Dbench.appendReps (default 5).
                if (appendRows.length > 0) {
                    int reps = Integer.getInteger("bench.appendReps", 5);
                    var appends = new LinkedHashMap<String, Object>();
                    // Protocol (Larry, 2026-12-10): the first timed cell of a process is discarded, so the first size runs
                    // its untimed append and reps once before it is measured.
                    {
                        int k = appendRows[0];
                        int[] rows = Arrays.copyOfRange(ids, depth, depth + k);
                        for (int rep = -1; rep < reps; rep++) { session.truncate(depth); session.append(rows, k - 1); }
                        session.truncate(depth);
                    }
                    for (int k : appendRows) {
                        int[] rows = Arrays.copyOfRange(ids, depth, depth + k);
                        var times = new ArrayList<Long>();
                        for (int rep = -1; rep < reps; rep++) {
                            session.truncate(depth);
                            long t = System.nanoTime();
                            session.append(rows, k - 1);
                            if (rep >= 0) times.add(System.nanoTime() - t);
                        }
                        session.truncate(depth);
                        times.sort(null);
                        long median = times.get(times.size() / 2);
                        appends.put(String.valueOf(k), Map.of("rows", k, "median_ms", ms(median), "min_ms", ms(times.get(0)),
                                "max_ms", ms(times.get(times.size() - 1)), "rows_per_s", k * 1e9 / median, "reps", reps));
                    }
                    summary.put("appends", appends);
                }

                try (var steps = Files.newBufferedWriter(out.resolve("steps.csv"))) {
                    steps.write("cycle,position,wall_ns,gpu_ns\n");
                    long[] cycleNs = new long[cycles];
                    long gpuTotal = 0;
                    var stepWall = new ArrayList<Long>();
                    var stepGpu = new ArrayList<Long>();
                    for (int c = 0; c < cycles; c++) {
                        session.truncate(depth);
                        long began = System.nanoTime();
                        for (int i = 0; i < decode; i++) {
                            long t = System.nanoTime();
                            float[] logits = session.decode(ids[depth + i]);
                            long wall = System.nanoTime() - t;
                            long gpu = model.lastStep().gpuNs();
                            steps.write((c + 1) + "," + (depth + i) + "," + wall + "," + gpu + "\n");
                            stepWall.add(wall);
                            stepGpu.add(gpu);
                            gpuTotal += gpu;
                            if (c == 0 && (i == 0 || i == decode / 2 || i == decode - 1)) probes.put(depth + i, dump(out, depth + i, logits));
                            else if (c > 0 && probes.containsKey(depth + i) && !probes.get(depth + i).equals(sha(logits)))
                                throw new IllegalStateException("decode cycle " + (c + 1) + " changed logits at " + (depth + i));
                        }
                        cycleNs[c] = System.nanoTime() - began;
                    }
                    long totalNs = Arrays.stream(cycleNs).sum();
                    long tokens = (long) cycles * decode;
                    summary.put("decode", Map.ofEntries(Map.entry("path", "session.decode(), teacher-forced, full logits read back each token (secondary figure)"),
                            Map.entry("cycles", cycles), Map.entry("tokens", tokens), Map.entry("tok_s", tokens * 1e9 / totalNs),
                            Map.entry("ms_per_token", ms(totalNs) / tokens), Map.entry("gpu_ms_per_token", gpuTotal / 1e6 / tokens),
                            Map.entry("gpu_ms_p50", ms(percentile(stepGpu, 50))), Map.entry("slow_steps", slow(stepGpu)),
                            Map.entry("cycle_tok_s", Arrays.stream(cycleNs).mapToDouble(ns -> decode * 1e9 / ns).boxed().toList()),
                            Map.entry("step_ms_p50", ms(percentile(stepWall, 50))), Map.entry("step_ms_p95", ms(percentile(stepWall, 95)))));
                }
                summary.put("probe_logits_sha256", probes);

                // The decode figure of record (Larry, 2026-12-11; Phase 3's baseline and MLX-parity gate): generate(),
                // which draws each token on the device and reads back only the token. One untimed cycle first (the
                // protocol discards a process's first timed cell), then GENERATION-CYCLES timed ones.
                if (generationCycles > 0) {
                    var gaps = new ArrayList<Long>();
                    var firsts = new ArrayList<Long>();
                    var genGpu = new ArrayList<Long>();
                    long tokens = 0, ns = 0;
                    session.truncate(depth - 1);
                    session.generate(new int[]{ids[depth - 1]}, decode, 0.7, 16999L);
                    try (var gen = Files.newBufferedWriter(out.resolve("generation.csv"));
                         var genSteps = Files.newBufferedWriter(out.resolve("generation-steps.csv"))) {
                        gen.write("cycle,seed,tokens,first_token_ns,wall_ns\n");
                        // Phase 3 (the maintainer, 2026-12-13): each drawing step's GPU time and key count; step i appends
                        // position depth - 1 + i, so it attends depth + i keys; gap_ns is the wall time since the previous token.
                        genSteps.write("cycle,index,keys,gap_ns,gpu_ns\n");
                        for (int c = 0; c < generationCycles; c++) {
                            session.truncate(depth - 1);
                            long seed = 17000L + c;
                            long t = System.nanoTime();
                            int[] made = session.generate(new int[]{ids[depth - 1]}, decode, 0.7, seed);
                            long wall = System.nanoTime() - t;
                            var timing = session.lastGeneration();
                            long[] gapNs = timing.interTokenNs(), gpuNs = timing.stepGpuNs();
                            for (long g : gapNs) gaps.add(g);
                            for (long g : gpuNs) genGpu.add(g);
                            for (int i = 0; i < gpuNs.length; i++)
                                genSteps.write((c + 1) + "," + i + "," + (depth + i) + "," + (i == 0 ? -1 : gapNs[i - 1]) + "," + gpuNs[i] + "\n");
                            firsts.add(timing.timeToFirstTokenNs());
                            tokens += made.length;
                            ns += wall;
                            gen.write((c + 1) + "," + seed + "," + made.length + "," + timing.timeToFirstTokenNs() + "," + wall + "\n");
                        }
                    }
                    summary.put("generation", Map.ofEntries(Map.entry("path", "generate(): device sampler (C2.7, T 0.7), only the token read back; one untimed cycle first"),
                            Map.entry("cycles", generationCycles), Map.entry("tokens", tokens), Map.entry("tok_s", tokens * 1e9 / ns),
                            Map.entry("inter_token_ms_p50", gaps.isEmpty() ? -1 : ms(percentile(gaps, 50))),
                            Map.entry("inter_token_ms_p95", gaps.isEmpty() ? -1 : ms(percentile(gaps, 95))),
                            Map.entry("first_token_ms_p50", ms(percentile(firsts, 50))),
                            Map.entry("gpu_ms_per_token", genGpu.stream().mapToLong(Long::longValue).sum() / 1e6 / genGpu.size()),
                            Map.entry("gpu_ms_p50", ms(percentile(genGpu, 50))), Map.entry("slow_steps", slow(genGpu))));
                }

                if (profile) {
                    session.truncate(depth);
                    model.profileDispatches(true);
                    var totals = new TreeMap<String, long[]>();
                    for (int i = 0; i < decode; i++) {
                        session.decode(ids[depth + i]);
                        for (var d : model.lastStep().dispatches()) {
                            long[] t = totals.computeIfAbsent(d.label().replaceAll("[0-9]+", "#"), k -> new long[2]);
                            t[0] += d.gpuNs();
                            t[1]++;
                        }
                    }
                    model.profileDispatches(false);
                    try (var p = Files.newBufferedWriter(out.resolve("dispatch-profile.csv"))) {
                        p.write("label,dispatches,total_ns,per_step_us\n");
                        for (var e : totals.entrySet())
                            p.write(e.getKey() + "," + e.getValue()[1] + "," + e.getValue()[0] + ","
                                    + String.format(Locale.ROOT, "%.3f", e.getValue()[0] / 1e3 / decode) + "\n");
                    }
                }
                // Phase 3: one profiled generate() cycle, by label ("head/..." and "final-norm/..." carry their own labels).
                if (profile && generationCycles > 0) {
                    session.truncate(depth - 1);
                    model.profileDispatches(true);
                    long profiledStart = System.nanoTime();
                    session.generate(new int[]{ids[depth - 1]}, decode, 0.7, 16998L);
                    long profiledWall = System.nanoTime() - profiledStart;
                    model.profileDispatches(false);
                    var steps = session.lastGeneration().stepDispatches();
                    // Phase 3 (the maintainer, 2026-12-14, item 1): the instrumentation cost, profiled against unprofiled
                    // for the same arm. The profiled cycle's wall time and each step's gap and GPU time, as generation-steps.csv.
                    try (var ps = Files.newBufferedWriter(out.resolve("generation-profile-steps.csv"))) {
                        var timing = session.lastGeneration();
                        long[] gapNs = timing.interTokenNs(), gpuNs = timing.stepGpuNs();
                        ps.write("# wall_ns " + profiledWall + ", tokens " + gpuNs.length + "\n");
                        ps.write("index,keys,gap_ns,gpu_ns,dispatch_gpu_ns\n");
                        for (int i = 0; i < gpuNs.length; i++) {
                            long sum = 0;
                            if (i < steps.size()) for (var d : steps.get(i)) sum += d.gpuNs();
                            ps.write(i + "," + (depth + i) + "," + (i == 0 ? -1 : gapNs[i - 1]) + "," + gpuNs[i] + "," + sum + "\n");
                        }
                    }
                    var totals = new TreeMap<String, long[]>();
                    for (var step : steps)
                        for (var d : step) {
                            long[] t = totals.computeIfAbsent(d.label().replaceAll("[0-9]+", "#"), k -> new long[2]);
                            t[0] += d.gpuNs();
                            t[1]++;
                        }
                    try (var p = Files.newBufferedWriter(out.resolve("generation-profile.csv"))) {
                        p.write("label,dispatches,total_ns,per_step_us\n");
                        for (var e : totals.entrySet())
                            p.write(e.getKey() + "," + e.getValue()[1] + "," + e.getValue()[0] + ","
                                    + String.format(Locale.ROOT, "%.3f", e.getValue()[0] / 1e3 / steps.size()) + "\n");
                    }
                }

                // Phase 3 (the maintainer, 2026-12-13): the post-prefill clock transient is tracked, not settled away. A
                // request as an application makes it, last in the process so it perturbs nothing above: generate() over the
                // whole DEPTH-token prompt from an empty session. Time to first token includes the prompt; every later
                // token's gap and GPU time go to request-steps.csv. -Dbench.request=false skips it.
                if (generationCycles > 0 && Boolean.parseBoolean(System.getProperty("bench.request", "true"))) {
                    session.truncate(0);
                    long began = System.nanoTime();
                    session.generate(Arrays.copyOf(ids, depth), decode, 0.7, 18000L);
                    long wall = System.nanoTime() - began;
                    var timing = session.lastGeneration();
                    long[] gapNs = timing.interTokenNs(), gpuNs = timing.stepGpuNs();
                    try (var r = Files.newBufferedWriter(out.resolve("request-steps.csv"))) {
                        r.write("index,keys,gap_ns,gpu_ns\n");
                        for (int i = 0; i < gpuNs.length; i++)
                            r.write(i + "," + (depth + i) + "," + (i == 0 ? -1 : gapNs[i - 1]) + "," + gpuNs[i] + "\n");
                    }
                    var gpuList = Arrays.stream(gpuNs).skip(1).boxed().toList();
                    var gapList = Arrays.stream(gapNs).boxed().toList();
                    summary.put("request", Map.of("path", "generate() over the whole prompt from an empty session (an application's request), last in the process",
                            "tokens", gpuNs.length, "wall_ms", ms(wall), "first_token_ms", ms(timing.timeToFirstTokenNs()),
                            "first16_gap_ms_mean", ms((long) gapList.stream().limit(16).mapToLong(Long::longValue).average().orElse(-1)),
                            "last64_gap_ms_mean", ms((long) gapList.stream().skip(Math.max(0, gapList.size() - 64)).mapToLong(Long::longValue).average().orElse(-1)),
                            "gpu_ms_p50", gpuList.isEmpty() ? -1 : ms(percentile(gpuList, 50)), "slow_steps", gpuList.isEmpty() ? 0 : slow(gpuList)));
                }

                var kv = model.kvUsage();
                summary.put("kv", Map.of("page_tokens", kv.pageTokens(), "pool_pages", kv.poolPages(),
                        "high_water_pages", kv.highWaterPages(), "high_water_mib", kv.highWaterPages() * 64L * 131072 / 1048576.0));
            }
        }
        Files.writeString(out.resolve("summary.json"), json(summary) + "\n");
        System.out.println("BENCH_COMPLETE");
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

    /** Steps whose GPU time exceeds 105% of the median (the 2b overnight rule for slow-step bursts). */
    private static long slow(List<Long> gpu) {
        long median = percentile(gpu, 50);
        return gpu.stream().filter(g -> g > median * 1.05).count();
    }

    private static long percentile(List<Long> values, int p) {
        var sorted = values.stream().sorted().toList();
        return sorted.get(Math.min(sorted.size() - 1, (int) Math.ceil(p / 100.0 * sorted.size()) - 1));
    }

    private static double ms(long ns) { return ns / 1e6; }

    private static byte[] bytes(float[] values) {
        var b = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(values);
        return b.array();
    }

    private static String sha(float[] values) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes(values)));
    }

    private static String dump(Path out, int position, float[] values) throws Exception {
        for (float v : values) if (!Float.isFinite(v)) throw new IllegalStateException("nonfinite logits at " + position);
        Files.write(out.resolve("logits-" + position + ".f32"), bytes(values));
        return sha(values);
    }

    private static String json(Object o) {
        if (o instanceof Map<?, ?> m) {
            var sb = new StringBuilder("{");
            for (var e : m.entrySet()) {
                if (sb.length() > 1) sb.append(", ");
                sb.append('"').append(e.getKey()).append("\": ").append(json(e.getValue()));
            }
            return sb.append('}').toString();
        }
        if (o instanceof List<?> l) return "[" + String.join(", ", l.stream().map(BenchRun::json).toList()) + "]";
        if (o instanceof String s) return '"' + s + '"';
        if (o instanceof Double d) return String.format(Locale.ROOT, "%.6g", d);
        return String.valueOf(o);
    }
}
