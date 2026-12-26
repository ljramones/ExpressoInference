import java.io.BufferedWriter;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.TimeUnit;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.BindingLayout;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.KernelBundle;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.nn.gpu.primitives.Sampler;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * Phase 3 slow-state probe (the maintainer, 2026-12-14 09:55, 10:00, 10:30, 10:40): what precedes our request's decode.
 *
 * <p>One process: the model opened at DEPTH + EXTRA (EXTRA = 1088, so 1,024-token requests fit; KV allocation follows
 * depth, as in BenchRun), a warm-up (BenchRun's: prefill of 512 tokens, one decode, truncate; the probe kernels once),
 * then the CELLS in the order given (the driver randomizes them). No request is discarded: the first cell's request is
 * request 1 of the JVM. The first non-split request (CTRL, W, Hr) is the reference: its tokens are what every later
 * request must draw, and t1 = its first token (a split arm before any reference draws t1 with the CPU twin, on the
 * clock, and says so). A cell that needs the prompt in KV (a prefix, REF) when the session doesn't hold it runs BenchRun's
 * setup prefill first. Context (DEPTH tokens of tokens-32k.csv), model and sampler seed (SEED, T 0.7) are the same in
 * every request.
 *
 * <p>A cell is ARM followed by modifiers, e.g. CTRL.p, G.p.t, CTRL.u, CTRL.p.g10000, CTRL.p.k10, CTRL.p.n1024:
 * <ul>
 *   <li>.p  prefix = BenchRun's order before its request (BenchRun.java lines 194, 215, 255): a PROFILED decode() cycle
 *           (truncate(DEPTH), profileDispatches(true), 128 teacher-forced session.decode() steps, false), then a PROFILED
 *           generate() cycle (truncate(DEPTH - 1), profileDispatches(true), generate([last], 128, 0.7, 16998), false),
 *           then truncate(0) and the request.</li>
 *   <li>.u  the same two cycles unprofiled (profileDispatches stays false): the same GPU work without the per-dispatch
 *           encoders and timestamp sampling. The no-profiling processes run only .u cells (and no tail).</li>
 *   <li>.gMS  an idle gap of MS ms after the prefix, before the request's prefill (the dose cell).</li>
 *   <li>.kK  K back-to-back prefills of the prompt: K - 1 discarded session.prefill() passes, then the request's own.</li>
 *   <li>.nN  N tokens drawn (default 128).</li>
 *   <li>.t  macmon telemetry (telemetry.py) runs through this cell (started before its prefix, stopped after its last
 *           token), so telemetry on/off is balanced within processes.</li>
 *   <li>.v  the powermetrics validation: at this cell's start, exactly
 *           {@code sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 -n 600 > powermetrics.txt} (60 s), with
 *           macmon kept running until it ends.</li>
 * </ul>
 * Arms (the request itself):
 * <ul>
 *   <li>CTRL  generate() over the whole prompt from an empty session (BenchRun's request path).</li>
 *   <li>A     split: session.prefill(prompt) (the same 512-row chunks; the last with the head and a logits read-back),
 *             then at once generate([t1], N - 1). After the decode, the CPU twin of the device draw (Sampler.reference,
 *             C2.7) checks t1 against the read-back logits.</li>
 *   <li>B, C, D  as A with 10, 100, 500 ms idle (Thread.sleep) between the prefill's return and generate().</li>
 *   <li>E     as A with a ~100 ms FMA-throughput dispatch in between (in-process, a second DynamisGPU Metal device).</li>
 *   <li>F     as A with a ~100 ms read of a 1 GiB buffer (48 passes) in between.</li>
 *   <li>G     as A with one disposable decode step on isolated state in between: a fork decodes t1 and is closed.</li>
 *   <li>Hr    the final prefill submission is r rows plus the draw: append() of the first DEPTH - r tokens (no head),
 *             then generate() over the last r (H1 = the setup path: prefill all but the last token).</li>
 *   <li>W     llama-bench's warm-up: truncate(0), one session.decode() of the first prompt token on an empty KV,
 *             truncate(0), then CTRL's request (the warm-up counts in the request's latency).</li>
 *   <li>CAN   as A with the canary trio (FMA latency chain, FMA throughput, 1 GiB read; ~2 ms each) right after the
 *             prefill and again right after the decode.</li>
 *   <li>REF   the fast-state reference, BenchRun's generate() cycle: truncate(DEPTH - 1), one untimed then one timed
 *             128-token generate() (no prefill; unprofiled).</li>
 * </ul>
 * With probe.tail > 0 (default 0) every request is followed by a profiled generate() tail of that many steps.
 * Every request row records its index in the JVM, the generate() calls, decode steps and profiled cycles before it,
 * and what ran right before its prefill.
 *
 * <p>Outputs in OUT: cells.csv, steps.csv (every decode step: command-buffer GPU ns, the gap since the previous token,
 * the host epoch ms its token was read; the GPU span ends at or just before it), profile.csv (the profiled cycles by
 * label), kernels.csv (probe kernels), summary.json, macmon.jsonl, powermetrics.txt (+ .start with the launch epoch ms).
 *
 * <p>Usage: StateProbe GGUF TOKENS.csv DEPTH CELLS OUT. Properties: probe.seed (18000), probe.extra (1088),
 * probe.tail (0), probe.kernels (true), probe.telemetry (path of telemetry.py), probe.covariates (path of covariates.py:
 * one snapshot per cell into covariates.jsonl, labelled by the cell's idx), probe.python (python3), workload sizes
 * probe.chainIters, probe.fmaCanaryIters, probe.fmaWorkIters, probe.readCanaryPasses, probe.readWorkPasses.
 */
public final class StateProbe {
    static final double TEMP = 0.7;
    static final int DECODE = 128;
    static final int TAIL = Integer.getInteger("probe.tail", 0);
    static final long SEED = Long.getLong("probe.seed", 18000L);
    static final int EXTRA = Integer.getInteger("probe.extra", 1088);
    static final Map<String, Integer> IDLE_MS = Map.of("A", 0, "B", 10, "C", 100, "D", 500);
    static final Set<String> ARMS = Set.of("CTRL", "REF", "CAN", "W", "A", "B", "C", "D", "E", "F", "G");

    record Cell(String spec, String arm, int k, int n, int rows, char prefix, int gapMs, boolean tele, boolean validate) {}

    static Cell parse(String spec) {
        String[] f = spec.split("\\.");
        String arm = f[0];
        int k = 1, n = DECODE, rows = 0, gap = 0;
        char prefix = '-';
        boolean tele = false, validate = false;
        if (arm.matches("H\\d+")) rows = Integer.parseInt(arm.substring(1));
        else if (!ARMS.contains(arm)) throw new IllegalArgumentException("cell " + spec);
        for (int i = 1; i < f.length; i++) {
            String m = f[i];
            if (m.equals("p") || m.equals("u")) prefix = m.charAt(0);
            else if (m.equals("t")) tele = true;
            else if (m.equals("v")) validate = tele = true;
            else if (m.matches("k\\d+")) k = Integer.parseInt(m.substring(1));
            else if (m.matches("n\\d+")) n = Integer.parseInt(m.substring(1));
            else if (m.matches("g\\d+")) gap = Integer.parseInt(m.substring(1));
            else throw new IllegalArgumentException("cell " + spec + ": modifier " + m);
        }
        if (k < 1 || n < 2 || (arm.startsWith("H") && (rows < 1 || rows > 512))) throw new IllegalArgumentException("cell " + spec);
        if (arm.equals("REF") && (k != 1 || n != DECODE || prefix != '-' || gap != 0)) throw new IllegalArgumentException("REF takes only .t");
        return new Cell(spec, arm, k, n, rows, prefix, gap, tele, validate);
    }

    /** Wall-clock anchor: epoch ms of a System.nanoTime() value (re-anchored at every cell). */
    static long anchorNs, anchorMs;

    static void anchor() {
        long a = System.nanoTime(), ms = System.currentTimeMillis(), b = System.nanoTime();
        anchorNs = a + (b - a) / 2;
        anchorMs = ms;
    }

    static double epochMs(long ns) { return anchorMs + (ns - anchorNs) / 1e6; }

    public static void main(String[] args) throws Exception {
        if (args.length != 5) throw new IllegalArgumentException("usage: StateProbe GGUF TOKENS.csv DEPTH CELLS OUT");
        Path gguf = Path.of(args[0]);
        int depth = Integer.parseInt(args[2]);
        List<Cell> cells = new ArrayList<>();
        for (String s : args[3].split(",")) if (!s.isBlank()) cells.add(parse(s.trim()));
        boolean anyTele = false;
        for (Cell c : cells) {
            if (c.n() + TAIL + 1 > EXTRA) throw new IllegalArgumentException(c.spec() + " needs probe.extra >= " + (c.n() + TAIL + 1));
            if (c.rows() >= depth) throw new IllegalArgumentException(c.spec() + ": rows >= depth");
            anyTele |= c.tele();
        }
        String telePy = System.getProperty("probe.telemetry", "");
        if (anyTele && !new File(telePy).isFile()) throw new IllegalArgumentException("telemetry cells need -Dprobe.telemetry=telemetry.py");
        Path out = Files.createDirectories(Path.of(args[4]));
        int[] ids = tokens(Path.of(args[1]), depth + DECODE + 1);
        int[] prompt = Arrays.copyOf(ids, depth);
        boolean useKernels = Boolean.parseBoolean(System.getProperty("probe.kernels", "true"));
        anchor();
        var summary = new TreeMap<String, Object>();
        summary.put("depth", depth);
        summary.put("capacity", depth + EXTRA);
        summary.put("seed", SEED);
        summary.put("tail", TAIL);
        summary.put("cells", args[3]);
        summary.put("started_ms", System.currentTimeMillis());
        try (var w = new Out(out); var tele = new Tele(out, telePy)) {
            long opening = System.nanoTime();
            try (var model = LlamaModel.open(gguf, depth + EXTRA, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
                 var session = model.session();
                 var kernels = useKernels ? new Kernels() : null) {
                summary.put("open_ms", (System.nanoTime() - opening) / 1e6);
                summary.put("load_total_ms", model.loadTimes().totalReadyNs() / 1e6);
                summary.put("kernels", kernels == null ? "off" : kernels.describe());
                var probe = new Probe(model, session, kernels, w, tele, ids, prompt, depth);
                // Warm-up (BenchRun's): compile the prefill and short-decode pipelines; the probe kernels once.
                session.prefill(Arrays.copyOf(ids, Math.min(depth, 512)));
                probe.dec(ids[Math.min(depth, 512)]);
                session.truncate(0);
                probe.before = "warm-up (prefill 512, one decode)";
                if (kernels != null) {
                    anchor();
                    kernels.canaries(w, -1, "WARM", "warm");
                }
                // No discarded request: the first cell's request is request 1 of the JVM. The first non-split request's
                // tokens are the reference (t1 = its first token) every later request must reproduce.
                for (int i = 0; i < cells.size(); i++) probe.cell(i, cells.get(i), cells.get(i).arm());
                summary.put("reference_hash", probe.refHash);
                summary.put("t1", probe.t1);
                var kv = model.kvUsage();
                summary.put("kv_pool_pages", kv.poolPages());
                summary.put("kv_high_water_pages", kv.highWaterPages());
                summary.put("generate_calls", probe.generateCalls);
                summary.put("decode_steps", probe.decodeSteps);
                summary.put("profiled_cycles", probe.profiledCycles);
            }
            summary.put("powermetrics", tele.pmLaunchMs > 0 ? "launched at " + tele.pmLaunchMs : "not run");
            summary.put("ended_ms", System.currentTimeMillis());
            Files.writeString(out.resolve("summary.json"), json(summary) + "\n");
        }
        System.out.println("PROBE_COMPLETE");
    }

    /** One process's model, session, kernels, telemetry, outputs and JVM history counters. */
    static final class Probe {
        final LlamaModel model;
        final LlamaModel.Session session;
        final Kernels kernels;
        final Out w;
        final Tele tele;
        final int[] ids, prompt;
        final int depth;
        int t1 = -1, requests = 0;
        long generateCalls = 0, decodeSteps = 0, profiledCycles = 0;
        String refHash = "", before = "start";

        Probe(LlamaModel model, LlamaModel.Session session, Kernels kernels, Out w, Tele tele, int[] ids, int[] prompt, int depth) {
            this.model = model; this.session = session; this.kernels = kernels; this.w = w; this.tele = tele; this.ids = ids;
            this.prompt = prompt; this.depth = depth;
        }

        int[] gen(int[] p, int n, long seed) {
            int[] t = session.generate(p, n, TEMP, seed);
            generateCalls++;
            decodeSteps += t.length;
            return t;
        }

        float[] dec(int token) {
            float[] l = session.decode(token);
            decodeSteps++;
            return l;
        }

        /** BenchRun's two cycles before its request (lines 194 and 215), profiled or not. Returns {wall ns, decode p50, generate p50}. */
        double[] prefix(int idx, String arm, String spec, boolean profiled) throws Exception {
            long t0 = System.nanoTime();
            session.truncate(depth);
            var decTotals = new TreeMap<String, Long>();
            long[] decGpu = new long[DECODE];
            model.profileDispatches(profiled);
            try {
                for (int i = 0; i < DECODE; i++) {
                    dec(ids[depth + i]);
                    var step = model.lastStep();
                    decGpu[i] = step.gpuNs();
                    for (var d : step.dispatches()) decTotals.merge(d.label().replaceAll("[0-9]+", "#"), d.gpuNs(), Long::sum);
                }
            } finally {
                model.profileDispatches(false);
            }
            session.truncate(depth - 1);
            model.profileDispatches(profiled);
            try {
                gen(new int[] {ids[depth - 1]}, DECODE, 16998L);
            } finally {
                model.profileDispatches(false);
            }
            var t = session.lastGeneration();
            if (profiled) {
                profiledCycles += 2;
                var genTotals = new TreeMap<String, Long>();
                for (var step : t.stepDispatches()) for (var d : step) genTotals.merge(d.label().replaceAll("[0-9]+", "#"), d.gpuNs(), Long::sum);
                for (var e : decTotals.entrySet())
                    w.profile.write(String.format(Locale.ROOT, "%d,%s,%s,prefix-decode,%s,%.3f%n", idx, arm, spec, e.getKey(), e.getValue() / 1e3 / DECODE));
                for (var e : genTotals.entrySet())
                    w.profile.write(String.format(Locale.ROOT, "%d,%s,%s,prefix-generate,%s,%.3f%n", idx, arm, spec, e.getKey(),
                            e.getValue() / 1e3 / Math.max(1, t.stepDispatches().size())));
            }
            before = profiled ? "profiled decode() + generate() cycles" : "unprofiled decode() + generate() cycles";
            return new double[] {System.nanoTime() - t0, pct(decGpu, 0, decGpu.length, 50), pct(t.stepGpuNs(), 0, t.stepGpuNs().length, 50)};
        }

        /** Runs one cell; returns its request's tokens (t1 first). */
        int[] cell(int idx, Cell c, String arm) throws Exception {
            anchor();
            // Per-request covariates (the maintainer, 12:30): thermal state, power, load, top processes, CI workers. In the
            // background from the cell's start, so top's 1 s sample overlaps the prefix cycles, not the request.
            String cov = System.getProperty("probe.covariates", "");
            Process covariates = cov.isEmpty() ? null : new ProcessBuilder(System.getProperty("probe.python", "python3"), cov,
                    w.dir.resolve("covariates.jsonl").toString(), Integer.toString(idx))
                    .redirectOutput(ProcessBuilder.Redirect.DISCARD).redirectError(ProcessBuilder.Redirect.appendTo(w.dir.resolve("covariates.err").toFile())).start();
            if (c.validate()) tele.validate(idx);
            tele.want(c.tele(), idx);
            // BenchRun's setup prefill (its step 1) when a cell needs the prompt in KV and the session doesn't hold it
            boolean needsPrompt = c.arm().equals("REF") || c.prefix() != '-';
            if (needsPrompt && session.position() < depth) {
                session.truncate(0);
                session.prefill(prompt);
                before = "setup prefill";
            }
            try {
                return c.arm().equals("REF") ? ref(idx, c) : request(idx, c, arm);
            } finally {
                tele.cellEnd();
                if (covariates != null && !covariates.waitFor(20, TimeUnit.SECONDS)) covariates.destroyForcibly();
            }
        }

        int[] request(int idx, Cell c, String arm) throws Exception {
            String a = c.arm();
            boolean split = !a.equals("CTRL") && !a.equals("W") && !a.startsWith("H");
            if ((a.equals("CAN") || a.equals("E") || a.equals("F")) && kernels == null)
                throw new IllegalStateException(a + " needs the probe kernels (probe.kernels=true)");
            long cellStart = System.nanoTime();
            double[] pre = {-1, -1, -1};
            if (c.prefix() != '-') pre = prefix(idx, arm, c.spec(), c.prefix() == 'p');
            if (c.gapMs() > 0) {
                Thread.sleep(c.gapMs());
                before += " + idle " + c.gapMs() + " ms";
            }
            session.truncate(0);
            long extraStart = System.nanoTime();
            for (int j = 1; j < c.k(); j++) {
                session.prefill(prompt);
                session.truncate(0);
                before = (c.k() - 1) + " extra prefills";
            }
            long extraNs = System.nanoTime() - extraStart;
            // the request: its index in the JVM and what the JVM had run before it
            requests++;
            String history = String.format(Locale.ROOT, "%d,%d,%d,%d,%s", requests, generateCalls, decodeSteps, profiledCycles,
                    before.replace(',', ';'));
            long reqStart = System.nanoTime();
            int[] tokens;
            long[] gpu, host;
            long prevHost, prefillEnd, callStart, finalSubmitGpu = -1, interventionGpu = -1, appendNs = -1, interventionNs = -1;
            String t1check = "-", intervention = "none";
            if (!split) {
                if (a.equals("W")) {   // llama-bench's warm-up: one decode on an empty KV, then an empty KV again
                    long w0 = System.nanoTime();
                    dec(ids[0]);
                    interventionGpu = model.lastStep().gpuNs();
                    session.truncate(0);
                    interventionNs = System.nanoTime() - w0;
                    intervention = "empty-KV decode";
                }
                int r = a.startsWith("H") ? c.rows() : depth;
                if (r < depth) {   // Hr: the first depth - r tokens without the head, then generate() over the last r
                    long a0 = System.nanoTime();
                    session.append(Arrays.copyOf(prompt, depth - r));
                    appendNs = System.nanoTime() - a0;
                }
                callStart = System.nanoTime();
                tokens = gen(Arrays.copyOfRange(prompt, depth - r, depth), c.n(), SEED);
                var t = session.lastGeneration();
                long[] g = t.stepGpuNs(), h = hostTimes(t, callStart);
                finalSubmitGpu = g[0];
                prefillEnd = h[0];
                prevHost = h[0];
                gpu = Arrays.copyOfRange(g, 1, g.length);
                host = Arrays.copyOfRange(h, 1, h.length);
            } else {
                float[] logits = session.prefill(prompt);
                prefillEnd = System.nanoTime();
                if (t1 < 0) {   // no reference request yet (the plan puts one first): draw t1 with the CPU twin, on the clock
                    t1 = Sampler.reference(logits, 0, logits.length, new Sampler.Draw(new Sampler.Settings((float) TEMP, 0, 1f, SEED), depth));
                    intervention = "t1 by the CPU twin + ";
                }
                switch (a) {
                    case "A", "B", "C", "D" -> {
                        int ms = IDLE_MS.get(a);
                        intervention = (intervention.equals("none") ? "" : intervention) + "idle " + ms + " ms";
                        if (ms > 0) Thread.sleep(ms);
                    }
                    case "E" -> {
                        intervention = (intervention.equals("none") ? "" : intervention) + "fma workload";
                        interventionGpu = kernels.run(w, idx, arm, "E", "fma", Kernels.FMA_WORK);
                    }
                    case "F" -> {
                        intervention = (intervention.equals("none") ? "" : intervention) + "read workload";
                        interventionGpu = kernels.run(w, idx, arm, "F", "read", Kernels.READ_WORK);
                    }
                    case "G" -> {
                        intervention = (intervention.equals("none") ? "" : intervention) + "fork decode";
                        try (var fork = session.fork(LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
                            fork.decode(t1);
                            decodeSteps++;
                            interventionGpu = model.lastStep().gpuNs();
                        }
                    }
                    case "CAN" -> {
                        intervention = (intervention.equals("none") ? "" : intervention) + "canaries";
                        interventionGpu = kernels.canaries(w, idx, arm, "pre");
                    }
                    default -> throw new IllegalArgumentException(a);
                }
                callStart = System.nanoTime();
                interventionNs = callStart - prefillEnd;
                int[] made = gen(new int[] {t1}, c.n() - 1, SEED);
                var t = session.lastGeneration();
                gpu = t.stepGpuNs();
                host = hostTimes(t, callStart);
                prevHost = callStart;
                tokens = new int[made.length + 1];
                tokens[0] = t1;
                System.arraycopy(made, 0, tokens, 1, made.length);
                if (a.equals("CAN")) {
                    anchor();
                    kernels.canaries(w, idx, arm, "post");
                }
                // The CPU twin of the device draw (C2.7) on this prefill's logits: is t1 the token it draws?
                int drawn = Sampler.reference(logits, 0, logits.length,
                        new Sampler.Draw(new Sampler.Settings((float) TEMP, 0, 1f, SEED), depth));
                t1check = drawn == t1 ? "ok" : "MISMATCH:" + drawn;
            }
            long lastToken = host.length > 0 ? host[host.length - 1] : prevHost;
            before = "request";
            if (TAIL > 0) {   // optional profiled tail, after the measured steps
                model.profileDispatches(true);
                try {
                    gen(new int[] {ids[depth]}, TAIL, SEED + 1);
                } finally {
                    model.profileDispatches(false);
                }
                profiledCycles++;
                var totals = new TreeMap<String, Long>();
                var steps = session.lastGeneration().stepDispatches();
                for (var step : steps) for (var d : step) totals.merge(d.label().replaceAll("[0-9]+", "#"), d.gpuNs(), Long::sum);
                for (var e : totals.entrySet())
                    w.profile.write(String.format(Locale.ROOT, "%d,%s,%s,tail,%s,%.3f%n", idx, arm, c.spec(), e.getKey(),
                            e.getValue() / 1e3 / Math.max(1, steps.size())));
                before = "request + profiled tail";
            }
            long[] gaps = new long[gpu.length];
            for (int i = 0; i < gpu.length; i++) gaps[i] = host[i] - (i == 0 ? prevHost : host[i - 1]);
            for (int i = 0; i < gpu.length; i++)
                w.steps.write(String.format(Locale.ROOT, "%d,%s,%s,%d,%d,%d,%d,%.3f%n", idx, arm, c.spec(), i, depth + 1 + i, gaps[i],
                        gpu[i], epochMs(host[i])));
            int m127 = Math.min(127, gpu.length);
            String h128 = hash(tokens, Math.min(DECODE, tokens.length));
            String same = refHash.isEmpty() ? "-" : (h128.equals(refHash) ? "same" : "DIFFERENT");
            if (refHash.isEmpty() && !split) {   // the first non-split request is the reference
                refHash = h128;
                t1 = tokens[0];
                same = "reference";
            }
            w.cells.write(String.join(",", List.of(
                    Integer.toString(idx), arm, c.spec(), Integer.toString(depth), Integer.toString(c.k()), Integer.toString(c.n()),
                    Integer.toString(c.rows()), String.valueOf(c.prefix()), Integer.toString(c.gapMs()), tele.state(), Long.toString(SEED),
                    history, intervention.replace(',', ';'),
                    d3(epochMs(cellStart)), d3(epochMs(reqStart)), d3(epochMs(prefillEnd)), d3(epochMs(callStart)), d3(epochMs(lastToken)),
                    d3(pre[0] < 0 ? -1 : pre[0] / 1e6), d3(pre[1]), d3(pre[2]), d3(extraNs / 1e6), d3((prefillEnd - reqStart) / 1e6),
                    d3(appendNs < 0 ? -1 : appendNs / 1e6), d3(interventionNs < 0 ? -1 : interventionNs / 1e6),
                    d3(interventionGpu < 0 ? -1 : interventionGpu / 1e6), d3(finalSubmitGpu < 0 ? -1 : finalSubmitGpu / 1e6),
                    d3((lastToken - reqStart) / 1e6), d3(gaps.length > 0 ? gaps[0] / 1e6 : -1), Integer.toString(gpu.length),
                    d3(pct(gpu, 0, gpu.length, 50)), d3(mean(gpu, 0, gpu.length)), d3(pct(gpu, 0, Math.min(32, gpu.length), 50)),
                    d3(pct(gpu, Math.max(0, gpu.length - 32), gpu.length, 50)), d3(pct(gaps, 0, gaps.length, 50)), d3(mean(gaps, 0, gaps.length)),
                    d3(m127 > 0 ? pct(gpu, 0, m127, 50) : -1), Integer.toString(tokens.length), hash(tokens, tokens.length), h128,
                    Integer.toString(tokens[0]), t1check, same, "-")) + "\n");
            w.flush();
            return tokens;
        }

        /** BenchRun's generate() cycle: an untimed whole cycle, then a timed one, from DEPTH - 1 (no new prefill). */
        int[] ref(int idx, Cell c) throws Exception {
            if (session.position() < depth - 1) throw new IllegalStateException("REF needs the prompt in KV (place it after a request)");
            session.truncate(depth - 1);
            long cellStart = System.nanoTime();
            gen(new int[] {ids[depth - 1]}, DECODE, 16999L);
            session.truncate(depth - 1);
            long callStart = System.nanoTime();
            int[] tokens = gen(new int[] {ids[depth - 1]}, DECODE, 17000L);
            var t = session.lastGeneration();
            long[] gpu = t.stepGpuNs(), host = hostTimes(t, callStart);
            long[] gaps = new long[gpu.length];
            for (int i = 0; i < gpu.length; i++) gaps[i] = host[i] - (i == 0 ? callStart : host[i - 1]);
            for (int i = 0; i < gpu.length; i++)
                w.steps.write(String.format(Locale.ROOT, "%d,REF,%s,%d,%d,%d,%d,%.3f%n", idx, c.spec(), i, depth + i, gaps[i], gpu[i], epochMs(host[i])));
            long last = host[host.length - 1];
            double p50 = pct(gpu, 0, gpu.length, 50);
            String history = String.format(Locale.ROOT, "%d,%d,%d,%d,%s", requests, generateCalls, decodeSteps, profiledCycles, before.replace(',', ';'));
            w.cells.write(String.join(",", List.of(
                    Integer.toString(idx), "REF", c.spec(), Integer.toString(depth), "1", Integer.toString(DECODE), "0", "-", "0", tele.state(),
                    "17000", history, "untimed + timed generate() cycle",
                    d3(epochMs(cellStart)), d3(epochMs(callStart)), d3(epochMs(callStart)), d3(epochMs(callStart)), d3(epochMs(last)),
                    "-1", "-1", "-1", "0", "-1", "-1", "-1", "-1", "-1", d3((last - callStart) / 1e6), d3(gaps[0] / 1e6),
                    Integer.toString(gpu.length), d3(p50), d3(mean(gpu, 0, gpu.length)), d3(pct(gpu, 0, Math.min(32, gpu.length), 50)),
                    d3(pct(gpu, Math.max(0, gpu.length - 32), gpu.length, 50)), d3(pct(gaps, 0, gaps.length, 50)), d3(mean(gaps, 0, gaps.length)),
                    d3(p50), Integer.toString(tokens.length), hash(tokens, tokens.length), hash(tokens, Math.min(DECODE, tokens.length)),
                    Integer.toString(tokens[0]), "-", "-", d3(p50))) + "\n");
            w.flush();
            before = "REF cycles";
            return tokens;
        }
    }

    static String d3(double v) { return String.format(Locale.ROOT, "%.3f", v); }

    /** Host nanoTime at which each token was read: the call start + time to first token, then the gaps. */
    static long[] hostTimes(LlamaModel.GenerationTiming t, long callStart) {
        long[] gpu = t.stepGpuNs(), gaps = t.interTokenNs();
        long[] h = new long[gpu.length];
        if (h.length == 0) return h;
        h[0] = callStart + t.timeToFirstTokenNs();
        for (int i = 1; i < h.length; i++) h[i] = h[i - 1] + gaps[i - 1];
        return h;
    }

    static double pct(long[] a, int from, int to, int p) {
        if (to <= from) return -1;
        long[] s = Arrays.copyOfRange(a, from, to);
        Arrays.sort(s);
        if (p == 50) return (s.length % 2 == 1 ? s[s.length / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2.0) / 1e6;
        return s[Math.min(s.length - 1, (int) Math.ceil(p / 100.0 * s.length) - 1)] / 1e6;
    }

    static double mean(long[] a, int from, int to) {
        if (to <= from) return -1;
        double s = 0;
        for (int i = from; i < to; i++) s += a[i];
        return s / 1e6 / (to - from);
    }

    static String hash(int[] t, int n) {
        try {
            var md = MessageDigest.getInstance("SHA-256");
            var b = ByteBuffer.allocate(4 * n).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < n; i++) b.putInt(t[i]);
            return HexFormat.of().formatHex(md.digest(b.array())).substring(0, 16);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    static String json(Map<String, Object> m) {
        var sb = new StringBuilder("{");
        for (var e : m.entrySet()) {
            if (sb.length() > 1) sb.append(", ");
            sb.append('"').append(e.getKey()).append("\": ");
            Object v = e.getValue();
            if (v instanceof Number) sb.append(v);
            else sb.append('"').append(String.valueOf(v).replace("\\", "\\\\").replace("\"", "\\\"")).append('"');
        }
        return sb.append('}').toString();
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

    /**
     * Telemetry under the probe's control: macmon (telemetry.py, 100 ms) per cell, and the one powermetrics validation run
     * (exactly sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 -n 600, stdout to powermetrics.txt) with macmon
     * kept on until it ends.
     */
    static final class Tele implements AutoCloseable {
        final Path out;
        final String py;
        Process macmon, pm;
        long pmLaunchMs = -1;

        Tele(Path out, String py) { this.out = out; this.py = py; }

        boolean validating() { return pm != null && pm.isAlive(); }

        String state() { return macmon != null && macmon.isAlive() ? (validating() ? "macmon+powermetrics" : "macmon") : "off"; }

        void validate(int idx) throws Exception {
            if (pm != null) throw new IllegalStateException("one powermetrics validation per process");
            pmLaunchMs = System.currentTimeMillis();
            pm = new ProcessBuilder("sudo", "-n", "/usr/bin/powermetrics", "--samplers", "gpu_power", "-i", "100", "-n", "600")
                    .redirectOutput(out.resolve("powermetrics.txt").toFile()).redirectError(out.resolve("powermetrics.err").toFile()).start();
            Files.writeString(out.resolve("powermetrics.start"), pmLaunchMs + " cell " + idx + "\n");
        }

        void want(boolean on, int idx) throws Exception {
            if (on && (macmon == null || !macmon.isAlive())) {
                macmon = new ProcessBuilder(System.getProperty("probe.python", "python3"), py, "macmon", out.resolve("macmon.jsonl").toString(), "100")
                        .redirectOutput(ProcessBuilder.Redirect.DISCARD).redirectError(out.resolve("macmon.err").toFile()).start();
                Thread.sleep(400);   // its first samples cover the cell's start
            } else if (!on && !validating()) {
                stopMacmon();
            }
        }

        void cellEnd() throws Exception {
            if (macmon != null && macmon.isAlive() && !validating()) {
                Thread.sleep(150);   // a last sample after the cell's last token
            }
        }

        void stopMacmon() throws Exception {
            if (macmon != null && macmon.isAlive()) {
                macmon.destroy();
                if (!macmon.waitFor(10, TimeUnit.SECONDS)) macmon.destroyForcibly();
            }
            macmon = null;
        }

        @Override public void close() throws Exception {
            if (pm != null && pm.isAlive()) pm.waitFor(70, TimeUnit.SECONDS);
            stopMacmon();
        }
    }

    /** The CSV outputs. */
    static final class Out implements AutoCloseable {
        final BufferedWriter cells, steps, profile, kernels;
        final Path dir;

        Out(Path dir) throws Exception {
            this.dir = dir;
            cells = Files.newBufferedWriter(dir.resolve("cells.csv"));
            steps = Files.newBufferedWriter(dir.resolve("steps.csv"));
            profile = Files.newBufferedWriter(dir.resolve("profile.csv"));
            kernels = Files.newBufferedWriter(dir.resolve("kernels.csv"));
            cells.write("idx,arm,spec,depth,k,n,rows,prefix,gap_ms,telemetry,seed,request_index,prior_generate_calls,prior_decode_steps,"
                    + "prior_profiled_cycles,before,intervention,cell_start_ms,request_start_ms,prefill_end_ms,decode_call_ms,last_token_ms,"
                    + "prefix_ms,prefix_decode_gpu_p50_ms,prefix_generate_gpu_p50_ms,extra_prefill_ms,prefill_ms,append_ms,intervention_ms,"
                    + "intervention_gpu_ms,final_submit_gpu_ms,request_ms,first_gap_ms,decode_steps,gpu_p50_ms,gpu_mean_ms,"
                    + "gpu_p50_first32_ms,gpu_p50_last32_ms,gap_p50_ms,gap_mean_ms,gpu_p50_127_ms,tokens,hash_all,hash_128,t1,t1_check,"
                    + "same_as_reference,ref_gpu_p50_ms\n");
            steps.write("idx,arm,spec,step,keys,gap_ns,gpu_ns,token_epoch_ms\n");
            profile.write("idx,arm,spec,when,label,per_step_us\n");
            kernels.write("idx,arm,when,kernel,param,start_epoch_ms,wall_ns,gpu_ns,rate,unit\n");
        }

        void flush() throws Exception {
            cells.flush();
            steps.flush();
            profile.flush();
            kernels.flush();
        }

        @Override public void close() throws Exception {
            try (cells; steps; profile; kernels) {
                flush();
            }
        }
    }

    /**
     * In-process probe kernels on a second DynamisGPU Metal device (its own command queue, the same GPU), through the
     * public compute API (MSL source bundles; no DynamisGPU change): an FMA latency chain (one threadgroup of 32 threads,
     * dependent FMAs: time ~ 1 / core clock), an FMA-throughput kernel (the whole GPU, 8 independent float4 chains per
     * thread), and a grid-stride uint4 read of a 1 GiB private buffer filled once (DRAM bandwidth). GPU time per
     * submission from DynamisGPU's command-buffer timestamps (gpuTime()).
     */
    static final class Kernels implements AutoCloseable {
        static final int CHAIN_ITERS = Integer.getInteger("probe.chainIters", 200_000);
        static final int FMA_CANARY = Integer.getInteger("probe.fmaCanaryIters", 1_000);
        static final int FMA_WORK = Integer.getInteger("probe.fmaWorkIters", 36_000);
        static final int READ_CANARY = Integer.getInteger("probe.readCanaryPasses", 1);
        static final int READ_WORK = Integer.getInteger("probe.readWorkPasses", 48);
        static final long READ_BYTES = 1L << 30;
        static final int FMA_GROUPS = 2560, FMA_LOCAL = 256, READ_GROUPS = 1280, READ_LOCAL = 256, CHAIN_LOCAL = 32;
        static final String SRC = """
                #include <metal_stdlib>
                using namespace metal;
                struct P { uint iters; uint n; uint passes; uint seed; };
                kernel void chain(device float *out [[buffer(0)]], constant P &p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
                  float a = 1.0f + float(tid) * 1e-7f; const float b = 0.9999999f, c = 1e-7f;
                  for (uint i = 0; i < p.iters; i++) { a = fma(a, b, c); a = fma(a, b, c); a = fma(a, b, c); a = fma(a, b, c); }
                  if (a == 1234.5f) out[tid] = a; }
                kernel void fma8(device float *out [[buffer(0)]], constant P &p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
                  float4 a0 = float4(1.0f + float(tid) * 1e-9f), a1 = a0 + 1e-3f, a2 = a0 + 2e-3f, a3 = a0 + 3e-3f,
                         a4 = a0 + 4e-3f, a5 = a0 + 5e-3f, a6 = a0 + 6e-3f, a7 = a0 + 7e-3f;
                  const float4 b = float4(0.9999999f), c = float4(1e-7f);
                  for (uint i = 0; i < p.iters; i++) {
                    a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
                    a4 = fma(a4, b, c); a5 = fma(a5, b, c); a6 = fma(a6, b, c); a7 = fma(a7, b, c); }
                  float4 s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
                  if (s.x + s.y + s.z + s.w == 1234.5f) out[tid] = s.x; }
                kernel void fill(device uint4 *a [[buffer(0)]], constant P &p [[buffer(1)]], uint tid [[thread_position_in_grid]],
                    uint n [[threads_per_grid]]) {
                  for (uint i = tid; i < p.n; i += n) { uint x = (i + p.seed) * 2654435761u; a[i] = uint4(x, x ^ 0x5bd1e995u, x + 0x27d4eb2fu, ~x); } }
                kernel void readgs(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant P &p [[buffer(2)]],
                    uint tid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
                  uint4 acc = 0;
                  for (uint r = 0; r < p.passes; r++) for (uint i = tid; i < p.n; i += n) acc = (acc ^ a[i]) + r;
                  uint v = acc.x ^ acc.y ^ acc.z ^ acc.w; if (v == 0x9e3779b9u) out[0] = v; }
                """;
        final GpuDevice device;
        final GpuComputePipeline chain, fma, fill, read;
        final GpuBuffer out, data;

        Kernels() {
            var adapter = GpuProvider.installed().stream().filter(p -> p.backend() == Backend.METAL)
                    .flatMap(p -> p.adapters().stream()).findFirst().orElseThrow(() -> new IllegalStateException("no Metal adapter"));
            device = adapter.open();
            var bundle = new KernelBundle("stateprobe", "1", Map.of(Backend.METAL,
                    new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE, SRC.getBytes(StandardCharsets.UTF_8))));
            var one = new BindingLayout(List.of(new BindingLayout.BufferBinding(0, Access.READ_WRITE, 4)), 16);
            var two = new BindingLayout(List.of(new BindingLayout.BufferBinding(0, Access.READ, 16),
                    new BindingLayout.BufferBinding(1, Access.READ_WRITE, 4)), 16);
            chain = device.pipeline(new PipelineDescriptor(bundle, "chain", one, new Dimensions(CHAIN_LOCAL, 1, 1), Map.of(), Set.of(), Set.of()));
            fma = device.pipeline(new PipelineDescriptor(bundle, "fma8", one, new Dimensions(FMA_LOCAL, 1, 1), Map.of(), Set.of(), Set.of()));
            fill = device.pipeline(new PipelineDescriptor(bundle, "fill", one, new Dimensions(FMA_LOCAL, 1, 1), Map.of(), Set.of(), Set.of()));
            read = device.pipeline(new PipelineDescriptor(bundle, "readgs", two, new Dimensions(READ_LOCAL, 1, 1), Map.of(), Set.of(), Set.of()));
            out = device.allocate(new BufferDescriptor(4L * FMA_GROUPS * FMA_LOCAL, EnumSet.of(BufferUsage.STORAGE), Placement.PRIVATE, "stateprobe.out"));
            data = device.allocate(new BufferDescriptor(READ_BYTES, EnumSet.of(BufferUsage.STORAGE), Placement.PRIVATE, "stateprobe.data"));
            submit(fill, Map.of(0, data), params(0, (int) (READ_BYTES / 16), 0, 7), new Dimensions(FMA_GROUPS, 1, 1));
        }

        String describe() {
            return String.format(Locale.ROOT, "chain %d iters x %d threads; fma %d/%d iters x %d x %d; read 1 GiB x %d/%d passes, %d x %d",
                    CHAIN_ITERS, CHAIN_LOCAL, FMA_CANARY, FMA_WORK, FMA_GROUPS, FMA_LOCAL, READ_CANARY, READ_WORK, READ_GROUPS, READ_LOCAL);
        }

        static byte[] params(int iters, int n, int passes, int seed) {
            return ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putInt(iters).putInt(n).putInt(passes).putInt(seed).array();
        }

        /** One submission; returns {wall ns, GPU ns}. */
        long[] submit(GpuComputePipeline p, Map<Integer, GpuBuffer> bindings, byte[] params, Dimensions groups) {
            long t0 = System.nanoTime();
            try (var e = device.encoder()) {
                e.dispatch(p, bindings, params, groups);
                try (var s = device.queue().submit(e)) {
                    if (!s.await(Duration.ofSeconds(30))) throw new IllegalStateException("probe kernel timed out");
                    long gpu = s.gpuTime().map(Duration::toNanos).orElse(-1L);
                    return new long[] {System.nanoTime() - t0, gpu};
                }
            }
        }

        /** Runs one kernel and writes its row; returns its GPU ns. */
        long run(Out w, int idx, String arm, String when, String kernel, int amount) throws Exception {
            long start = System.nanoTime();
            long[] r;
            double work;
            String unit;
            switch (kernel) {
                case "chain" -> {
                    r = submit(chain, Map.of(0, out), params(amount, 0, 0, 0), new Dimensions(1, 1, 1));
                    work = 4.0 * amount;   // dependent FMAs per thread
                    unit = "dep_fma_per_ns";
                }
                case "fma" -> {
                    r = submit(fma, Map.of(0, out), params(amount, 0, 0, 0), new Dimensions(FMA_GROUPS, 1, 1));
                    work = 64.0 * amount * FMA_GROUPS * FMA_LOCAL;   // 8 float4 FMAs = 64 flops per iteration per thread
                    unit = "gflop_s";
                }
                case "read" -> {
                    r = submit(read, Map.of(0, data, 1, out), params(0, (int) (READ_BYTES / 16), amount, 0), new Dimensions(READ_GROUPS, 1, 1));
                    work = (double) READ_BYTES * amount;
                    unit = "gb_s";
                }
                default -> throw new IllegalArgumentException(kernel);
            }
            double rate = r[1] > 0 ? work / r[1] : -1;   // per ns: dep FMAs/ns; flops/ns = GFLOP/s; bytes/ns = GB/s
            w.kernels.write(String.format(Locale.ROOT, "%d,%s,%s,%s,%d,%.3f,%d,%d,%.4f,%s%n", idx, arm, when, kernel, amount,
                    epochMs(start), r[0], r[1], rate, unit));
            return r[1];
        }

        /** The canary trio, each its own submission; returns their summed GPU ns. */
        long canaries(Out w, int idx, String arm, String when) throws Exception {
            return run(w, idx, arm, when, "chain", CHAIN_ITERS) + run(w, idx, arm, when, "fma", FMA_CANARY)
                    + run(w, idx, arm, when, "read", READ_CANARY);
        }

        @Override public void close() {
            try (device; chain; fma; fill; read; out; data) {
                // closed in reverse order
            }
        }
    }
}
