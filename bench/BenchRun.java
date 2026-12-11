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
 * profiled, dispatch-profile.csv. PRECISION is packed (the API default) or direct (FP16-reconstructed 512-row prefill,
 * as the accuracy gates use); it changes prompt processing only. Usage:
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
            case "direct" -> LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512;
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
        summary.put("attention", System.getProperty("expresso.attention", "f16"));   // Phase 2a W2 opt-in (MetalGraph)
        summary.put("prefill", System.getProperty("expresso.prefill", "f16"));   // Phase 2a W3 opt-in (MetalGraph)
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
                    // Cliff check (Larry, 2026-12-10): -Dbench.appendModes=single,chunk16,single-noattn,chunk16-noattn times
                    // each append size in every mode, interleaved per size. chunk16: the append as successive passes of
                    // at most 16 rows (SKINNY + C2.4), the head only after the last; -noattn: attention kernels skipped
                    // (expresso.bench.skipAttention). The default (single) keeps the gate campaign's keys.
                    String[] modes = System.getProperty("bench.appendModes", "single").split(",");
                    // Protocol (Larry, 2026-12-10): the first timed cell of a process is discarded.
                    {
                        int k = appendRows[0];
                        int[] rows = Arrays.copyOfRange(ids, depth, depth + k);
                        for (int rep = -1; rep < reps; rep++) { session.truncate(depth); session.append(rows, k - 1); }
                        session.truncate(depth);
                    }
                    for (int k : appendRows) {
                        int[] rows = Arrays.copyOfRange(ids, depth, depth + k);
                        for (String mode : modes) {
                            boolean chunked = mode.startsWith("chunk16"), skip = mode.contains("noattn"), recon = mode.contains("recon");
                            System.setProperty("expresso.bench.skipAttention", String.valueOf(skip));
                            // -recon: FP16 weight reconstruction at this row count (needs PRECISION direct)
                            System.setProperty("expresso.bench.reconstructAny", String.valueOf(recon));
                            // -nounpack: the reconstruction's dense GEMM alone (unpack skipped; stale weights)
                            System.setProperty("expresso.bench.skipUnpack", String.valueOf(mode.contains("nounpack")));
                            var times = new ArrayList<Long>();
                            for (int rep = -1; rep < reps; rep++) {
                                session.truncate(depth);
                                long t = System.nanoTime();
                                if (!chunked) session.append(rows, k - 1);
                                else for (int o = 0; o < k; o += 16) {
                                    int[] part = Arrays.copyOfRange(rows, o, Math.min(k, o + 16));
                                    if (o + 16 >= k) session.append(part, part.length - 1);
                                    else session.append(part);
                                }
                                if (rep >= 0) times.add(System.nanoTime() - t);
                            }
                            System.setProperty("expresso.bench.skipAttention", "false");
                            System.setProperty("expresso.bench.reconstructAny", "false");
                            System.setProperty("expresso.bench.skipUnpack", "false");
                            session.truncate(depth);
                            times.sort(null);
                            long median = times.get(times.size() / 2);
                            appends.put(modes.length == 1 && mode.equals("single") ? String.valueOf(k) : k + ":" + mode,
                                    Map.of("rows", k, "mode", mode, "median_ms", ms(median), "min_ms", ms(times.get(0)),
                                    "max_ms", ms(times.get(times.size() - 1)), "rows_per_s", k * 1e9 / median, "reps", reps));
                        }
                    }
                    summary.put("appends", appends);
                }

                try (var steps = Files.newBufferedWriter(out.resolve("steps.csv"))) {
                    steps.write("cycle,position,wall_ns,gpu_ns\n");
                    long[] cycleNs = new long[cycles];
                    long gpuTotal = 0;
                    var stepWall = new ArrayList<Long>();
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
                            gpuTotal += gpu;
                            if (c == 0 && (i == 0 || i == decode / 2 || i == decode - 1)) probes.put(depth + i, dump(out, depth + i, logits));
                            else if (c > 0 && probes.containsKey(depth + i) && !probes.get(depth + i).equals(sha(logits)))
                                throw new IllegalStateException("decode cycle " + (c + 1) + " changed logits at " + (depth + i));
                        }
                        cycleNs[c] = System.nanoTime() - began;
                    }
                    long totalNs = Arrays.stream(cycleNs).sum();
                    long tokens = (long) cycles * decode;
                    summary.put("decode", Map.of("cycles", cycles, "tokens", tokens, "tok_s", tokens * 1e9 / totalNs,
                            "ms_per_token", ms(totalNs) / tokens, "gpu_ms_per_token", gpuTotal / 1e6 / tokens,
                            "cycle_tok_s", Arrays.stream(cycleNs).mapToDouble(ns -> decode * 1e9 / ns).boxed().toList(),
                            "step_ms_p50", ms(percentile(stepWall, 50)), "step_ms_p95", ms(percentile(stepWall, 95))));
                }
                summary.put("probe_logits_sha256", probes);

                if (generationCycles > 0) {
                    var gaps = new ArrayList<Long>();
                    var firsts = new ArrayList<Long>();
                    long tokens = 0, ns = 0;
                    try (var gen = Files.newBufferedWriter(out.resolve("generation.csv"))) {
                        gen.write("cycle,seed,tokens,first_token_ns,wall_ns\n");
                        for (int c = 0; c < generationCycles; c++) {
                            session.truncate(depth - 1);
                            long seed = 17000L + c;
                            long t = System.nanoTime();
                            int[] made = session.generate(new int[]{ids[depth - 1]}, decode, 0.7, seed);
                            long wall = System.nanoTime() - t;
                            var timing = session.lastGeneration();
                            for (long g : timing.interTokenNs()) gaps.add(g);
                            firsts.add(timing.timeToFirstTokenNs());
                            tokens += made.length;
                            ns += wall;
                            gen.write((c + 1) + "," + seed + "," + made.length + "," + timing.timeToFirstTokenNs() + "," + wall + "\n");
                        }
                    }
                    summary.put("generation", Map.of("cycles", generationCycles, "tokens", tokens, "tok_s", tokens * 1e9 / ns,
                            "inter_token_ms_p50", gaps.isEmpty() ? -1 : ms(percentile(gaps, 50)),
                            "inter_token_ms_p95", gaps.isEmpty() ? -1 : ms(percentile(gaps, 95)),
                            "first_token_ms_p50", ms(percentile(firsts, 50))));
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
