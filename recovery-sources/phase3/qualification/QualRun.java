import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LogitBias;

/**
 * Phase 3 qualification, our engine (the maintainer's approved protocol, 2026-12-14 17:25): one fresh process, one timed
 * request, exit.
 *
 * <p>The process opens the model (capacity = prompt + NGEN, prefill precision FP16 reconstruction; under
 * {@code -Dexpresso.numeric=fast-exact} the engine itself switches to fast exact with the packed precision, as in the bits
 * gate), then makes ONE request, the application's path (StateProbe's CTRL arm): {@code generate()} over the whole raw
 * prompt from an empty session, greedy (temperature 0), NGEN tokens. There is no warm-up before it and no profiled cycle
 * anywhere in a timed process: {@code profileDispatches} is called only under {@code -Dqual.routes.profile=true}, which
 * campaign.py passes only to the untimed reference processes (they run with {@code -Dqual.ref=false}; this class refuses
 * it otherwise).
 *
 * <p>The prompt is the token-id file the campaign gives every engine (BOS first, no chat template). End of generation:
 * {@code -Dqual.eog=stop} (default) is the plain path, which stops at an end-of-generation token, so a request that draws
 * one returns fewer than NGEN tokens and the campaign marks it invalid; {@code -Dqual.eog=mask} masks the three
 * end-of-generation ids with a device LogitBias (-inf), llama.cpp's --ignore-eos semantics, at the bias path's extra cost.
 *
 * <p>After the timed request, {@code -Dqual.ref=true} (default) runs the REF cycles for the REF rule (state-check.py's):
 * truncate(prompt - 1), one untimed then one timed NGEN-token greedy generate() from the last prompt token, unprofiled.
 * They run after the request, so they can't affect it.
 *
 * <p>Per-step times (Larry, 2026-12-14 18:35 and 18:40) are the engine's own: every {@code generate()} already awaits each
 * step (it needs the drawn token) and then reads the command buffer's GPU time (DynamisGPU's completion data, GPUEndTime -
 * GPUStartTime) and the host time it read the token. This class reads {@code lastGeneration()} once, after the request
 * returns: no wait, readback or synchronization per step. {@code -Dqual.steps=false} (the recording-off arm of
 * recording-ab.py) reads only the scalar time to first token and skips the per-step arrays and the REF cycles. Both modes
 * record the steps the engine submitted ahead in the request (the session's own pipelining counter, read once after it)
 * and decode_wall_tok_s = (NGEN - 1) / (request wall - TTFT), the same figure in both.
 *
 * <p>Routes (Larry, 2026-12-14 23:22): after the request, its timings and the REF cycles, {@code routes} holds the route
 * state of the kernel objects the graph holds (RouteProbe: RouteCheck's "state" map, read by reflection, no GPU work). Only
 * with {@code -Dqual.routes.profile=true}, after everything else: one profiled generate() of RouteProbe.STEPS (32) tokens
 * from the last prompt token (truncated to depth - 1 first, as RouteCheck) and {@code route_labels_per_step}, the raw
 * dispatch labels per step (digits kept); steps 2..32 must be identical, else the process exits 1 after its output.
 *
 * <p>Output: OUT/request.json (the tokens, the engine-reported prompt count = position - generated, per-step GPU times and
 * gaps, TTFT, request wall time, the REF figures, the routes) and "QUAL_COMPLETE" on stdout as the last line.
 *
 * <p>Usage: QualRun GGUF IDS.txt NGEN OUT   (IDS.txt: one token id per line)
 */
public final class QualRun {
    static final long SEED = 18000L;
    static final int[] EOG = {128001, 128008, 128009};

    public static void main(String[] args) throws Exception {
        if (args.length != 4) throw new IllegalArgumentException("usage: QualRun GGUF IDS.txt NGEN OUT");
        Path gguf = Path.of(args[0]);
        int[] prompt = ids(Path.of(args[1]));
        int ngen = Integer.parseInt(args[2]);
        Path out = Files.createDirectories(Path.of(args[3]));
        String eog = System.getProperty("qual.eog", "stop");
        if (!eog.equals("stop") && !eog.equals("mask")) throw new IllegalArgumentException("qual.eog must be stop or mask: " + eog);
        boolean steps = Boolean.parseBoolean(System.getProperty("qual.steps", "true"));
        boolean ref = steps && Boolean.parseBoolean(System.getProperty("qual.ref", "true"));
        boolean profile = Boolean.parseBoolean(System.getProperty("qual.routes.profile", "false"));
        // the approved protocol: no profiled cycle anywhere in a timed process. campaign.py passes the property only to
        // the untimed reference processes, which run with -Dqual.ref=false; anything else is refused here too
        if (profile && Boolean.parseBoolean(System.getProperty("qual.ref", "true")))
            throw new IllegalArgumentException("qual.routes.profile is for the untimed reference processes only (-Dqual.ref=false)");
        if (profile && ngen < RouteProbe.STEPS) throw new IllegalArgumentException("qual.routes.profile needs NGEN >= " + RouteProbe.STEPS);
        int depth = prompt.length;
        if (depth < 2 || ngen < 2) throw new IllegalArgumentException("prompt and NGEN must be at least 2");
        var r = new LinkedHashMap<String, Object>();
        r.put("engine", "ExpressoInference");
        r.put("path", "generate() over the whole raw prompt from an empty session; greedy; no warm-up; no profiling");
        r.put("depth", depth);
        r.put("ngen", ngen);
        r.put("capacity", depth + ngen);
        r.put("eog", eog);
        r.put("steps_recorded", String.valueOf(steps));
        r.put("route_profile", String.valueOf(profile));
        r.put("prompt_sha256", sha(prompt, depth));
        r.put("prompt_first", prompt[0]);
        var props = new TreeMap<String, Object>();
        for (String k : System.getProperties().stringPropertyNames())
            if (k.startsWith("expresso.") || k.startsWith("qual.")) props.put(k, System.getProperty(k));
        r.put("properties", props);
        r.put("java", System.getProperty("java.version") + " " + System.getProperty("java.vm.name"));
        r.put("jvm_start_epoch_ms", ProcessHandle.current().info().startInstant().map(i -> (Object) i.toEpochMilli()).orElse(-1L));
        long opening = System.nanoTime();
        boolean routeLabelsOk = true;
        r.put("open_start_epoch_ms", System.currentTimeMillis());
        try (var model = LlamaModel.open(gguf, depth + ngen, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
             var session = model.session()) {
            r.put("open_ms", (System.nanoTime() - opening) / 1e6);
            r.put("load_total_ms", model.loadTimes().totalReadyNs() / 1e6);
            r.put("numeric_mode", model.numericMode().name());
            r.put("attention", model.attentionKernels());
            r.put("pipelining", String.valueOf(model.pipelinesGenerate()));
            LogitBias bias = null;
            if (eog.equals("mask")) {
                var m = new BitSet();
                for (int t : EOG) m.set(t);
                bias = LogitBias.mask(m);
            }
            // ---- the timed request
            long requestStartMs = System.currentTimeMillis();
            long callStart = System.nanoTime();
            int[] tokens = bias == null ? session.generate(prompt, ngen, 0.0, SEED) : session.generate(prompt, ngen, 0.0, SEED, bias);
            long callEnd = System.nanoTime();
            long requestEndMs = System.currentTimeMillis();
            int ahead = aheadSteps(session);   // the engine's own counter, read once after the request
            var t = session.lastGeneration();
            int position = session.position();
            int n = tokens.length;
            long ttft = t.timeToFirstTokenNs();
            r.put("ahead_steps", ahead);
            r.put("decode_wall_tok_s", callEnd - callStart - ttft > 0 ? (n - 1) * 1e9 / (callEnd - callStart - ttft) : -1);
            r.put("request_start_epoch_ms", requestStartMs);
            r.put("request_end_epoch_ms", requestEndMs);
            r.put("first_token_epoch_ms", requestStartMs + t.timeToFirstTokenNs() / 1e6);
            r.put("position_after", position);
            r.put("prompt_tokens_engine", position - n);   // the engine's KV position minus what it generated
            r.put("n_tokens", n);
            r.put("tokens", tokens);
            r.put("tokens_sha256", sha(tokens, n));
            int eogCount = 0;
            for (int x : tokens) for (int e : EOG) if (x == e) eogCount++;
            r.put("eog_in_tokens", eogCount);
            r.put("ttft_ms", t.timeToFirstTokenNs() / 1e6);
            r.put("request_ms", (callEnd - callStart) / 1e6);
            r.put("prompt_tok_s", t.timeToFirstTokenNs() > 0 ? depth * 1e9 / t.timeToFirstTokenNs() : -1);
            if (!steps) {   // recording off: nothing per step is read
                r.put("ref_tokens", 0);
                var kv0 = model.kvUsage();
                r.put("kv_pool_pages", kv0.poolPages());
                r.put("kv_high_water_pages", kv0.highWaterPages());
                routeLabelsOk = routes(model, session, prompt, bias, profile, r);
                r.put("end_epoch_ms", System.currentTimeMillis());
                finish(r, out, routeLabelsOk);
                return;
            }
            long[] gpu = t.stepGpuNs(), gaps = t.interTokenNs();
            r.put("step_gpu_ms", ms(gpu));
            r.put("inter_token_ms", ms(gaps));
            // decode = the steps after the first token (token 0 comes from the prompt's last pass)
            long[] dec = gpu.length > 1 ? Arrays.copyOfRange(gpu, 1, gpu.length) : new long[0];
            long gapSum = 0;
            for (long g : gaps) gapSum += g;
            r.put("decode_steps", dec.length);
            r.put("decode_gpu_p50_ms", median(dec));
            r.put("decode_gpu_mean_ms", mean(dec));
            r.put("decode_gap_p50_ms", median(gaps));
            r.put("decode_gap_mean_ms", mean(gaps));
            r.put("decode_tok_s", gapSum > 0 ? gaps.length * 1e9 / gapSum : -1);
            r.put("first_step_gpu_ms", gpu.length > 0 ? gpu[0] / 1e6 : -1);
            // ---- the REF cycles (after the request; not timed as part of it)
            if (ref) {
                session.truncate(depth - 1);
                if (bias == null) session.generate(new int[] {prompt[depth - 1]}, ngen, 0.0, SEED + 1);
                else session.generate(new int[] {prompt[depth - 1]}, ngen, 0.0, SEED + 1, bias);
                session.truncate(depth - 1);
                int[] refTokens = bias == null ? session.generate(new int[] {prompt[depth - 1]}, ngen, 0.0, SEED + 2)
                        : session.generate(new int[] {prompt[depth - 1]}, ngen, 0.0, SEED + 2, bias);
                var rt = session.lastGeneration();
                long[] rg = rt.stepGpuNs(), rgap = rt.interTokenNs();
                long rs = 0;
                for (long g : rgap) rs += g;
                r.put("ref_tokens", refTokens.length);
                r.put("ref_gpu_p50_ms", median(rg));
                r.put("ref_gap_p50_ms", median(rgap));
                r.put("ref_tok_s", rs > 0 ? rgap.length * 1e9 / rs : -1);
            } else {
                r.put("ref_tokens", 0);
            }
            var kv = model.kvUsage();
            r.put("kv_pool_pages", kv.poolPages());
            r.put("kv_high_water_pages", kv.highWaterPages());
            routeLabelsOk = routes(model, session, prompt, bias, profile, r);
        }
        r.put("end_epoch_ms", System.currentTimeMillis());
        finish(r, out, routeLabelsOk);
    }

    /**
     * After the request, its timings and the REF cycles: the route state, read by reflection (no GPU work). Then, only
     * with -Dqual.routes.profile=true (the untimed reference processes): one profiled generate() of RouteProbe.STEPS
     * tokens from the last prompt token after truncate(depth - 1), with the request's own end-of-generation path, and its
     * per-step dispatch labels. Returns false if the profiled steps differ or the cycle failed.
     */
    static boolean routes(LlamaModel model, LlamaModel.Session session, int[] prompt, LogitBias bias, boolean profile,
                          Map<String, Object> r) {
        r.put("routes", RouteProbe.state(model));
        if (!profile) return true;
        int depth = prompt.length;
        try {
            session.truncate(depth - 1);
            model.profileDispatches(true);
            try {
                if (bias == null) session.generate(new int[] {prompt[depth - 1]}, RouteProbe.STEPS, 0.0, SEED + 3);
                else session.generate(new int[] {prompt[depth - 1]}, RouteProbe.STEPS, 0.0, SEED + 3, bias);
            } finally {
                model.profileDispatches(false);
            }
            return RouteProbe.labels(session.lastGeneration(), r);
        } catch (RuntimeException e) {
            r.put("route_labels_error", String.valueOf(e));
            r.put("route_profiled_steps", 0);
            r.put("route_labels_steps_identical", false);
            return false;
        }
    }

    /** request.json, then QUAL_COMPLETE; a profiled cycle whose steps differ (or that failed) then exits 1 (fail closed). */
    static void finish(Map<String, Object> r, Path out, boolean routeLabelsOk) throws Exception {
        Files.writeString(out.resolve("request.json"), json(r) + "\n");
        System.out.println("QUAL_COMPLETE");
        if (!routeLabelsOk)
            throw new IllegalStateException("route labels: the profiled steps 2.." + RouteProbe.STEPS + " differ or the cycle failed (request.json)");
    }

    /** The steps the last pipelined generate() submitted before reading the previous token: the session's package-private
     *  counter (LlamaModel.Session.stepsSubmittedAhead, the engine's test hook), read by reflection after the request; -1 if
     *  the arm has no such counter (the checks then fail closed). */
    static int aheadSteps(Object session) {
        try {
            var m = session.getClass().getDeclaredMethod("stepsSubmittedAhead");
            m.setAccessible(true);
            return (Integer) m.invoke(session);
        } catch (ReflectiveOperationException | RuntimeException e) {
            return -1;
        }
    }

    static int[] ids(Path p) throws Exception {
        var lines = Files.readAllLines(p);
        var v = new ArrayList<Integer>();
        for (String l : lines) {
            if (l.isBlank()) continue;
            v.add(Integer.parseInt(l.trim()));
        }
        int[] a = new int[v.size()];
        for (int i = 0; i < a.length; i++) a[i] = v.get(i);
        return a;
    }

    /** SHA-256 hex of the ids as "a,b,c" (UTF-8): the campaign's prompt and token hash, the same in every engine. */
    static String sha(int[] t, int n) throws Exception {
        var sb = new StringBuilder();
        for (int i = 0; i < n; i++) {
            if (i > 0) sb.append(',');
            sb.append(t[i]);
        }
        var md = MessageDigest.getInstance("SHA-256");
        return HexFormat.of().formatHex(md.digest(sb.toString().getBytes(StandardCharsets.UTF_8)));
    }

    static double[] ms(long[] a) {
        double[] d = new double[a.length];
        for (int i = 0; i < a.length; i++) d[i] = a[i] / 1e6;
        return d;
    }

    static double median(long[] a) {
        if (a.length == 0) return -1;
        for (long x : a) if (x < 0) return -1;   // a step without a GPU timestamp: no figure (the campaign fails closed)
        long[] s = a.clone();
        Arrays.sort(s);
        return (s.length % 2 == 1 ? s[s.length / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2.0) / 1e6;
    }

    static double mean(long[] a) {
        if (a.length == 0) return -1;
        double s = 0;
        for (long x : a) {
            if (x < 0) return -1;
            s += x;
        }
        return s / 1e6 / a.length;
    }

    static String json(Map<String, Object> m) {
        var sb = new StringBuilder("{");
        for (var e : m.entrySet()) {
            if (sb.length() > 1) sb.append(",\n ");
            sb.append('"').append(e.getKey()).append("\": ").append(value(e.getValue()));
        }
        return sb.append('}').toString();
    }

    static String value(Object v) {
        if (v instanceof RouteProbe.Json j) return j.text();
        if (v instanceof Boolean b) return b.toString();
        if (v instanceof Double d) return Double.isFinite(d) ? String.format(Locale.ROOT, "%.6f", d) : "null";
        if (v instanceof Number) return v.toString();
        if (v instanceof int[] a) {
            var sb = new StringBuilder("[");
            for (int i = 0; i < a.length; i++) sb.append(i > 0 ? "," : "").append(a[i]);
            return sb.append(']').toString();
        }
        if (v instanceof double[] a) {
            var sb = new StringBuilder("[");
            for (int i = 0; i < a.length; i++) sb.append(i > 0 ? "," : "").append(String.format(Locale.ROOT, "%.6f", a[i]));
            return sb.append(']').toString();
        }
        if (v instanceof Map<?, ?> mm) {
            var sb = new StringBuilder("{");
            for (var e : mm.entrySet()) {
                if (sb.length() > 1) sb.append(", ");
                sb.append(str(String.valueOf(e.getKey()))).append(": ").append(str(String.valueOf(e.getValue())));
            }
            return sb.append('}').toString();
        }
        if (v instanceof List<?> l) {
            var sb = new StringBuilder("[");
            for (int i = 0; i < l.size(); i++) sb.append(i > 0 ? "," : "").append(value(l.get(i)));
            return sb.append(']').toString();
        }
        return str(String.valueOf(v));
    }

    static String str(String s) {
        var sb = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                    else sb.append(c);
                }
            }
        }
        return sb.append('"').toString();
    }
}
