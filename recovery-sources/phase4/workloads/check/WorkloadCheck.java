import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.Speculation;

/**
 * Phase 4, the workloads' untimed property check (one process per workload and depth; GPU, run through the machine's
 * GPU-step wrapper, never inside a timing window). Nothing here is timed and no time is recorded.
 *
 * <p>The process opens the model (capacity = prompt + NGEN + 64, the load's default precision; under
 * {@code -Dexpresso.numeric=fast-exact} the engine switches to fast exact itself), then, each in a fresh session (the
 * request path: {@code generate()} over the whole prompt from an empty session, greedy, seed 18000, NGEN tokens):
 * <ol>
 *   <li>plain generation, pipelined (the default): its tokens and the steps it submitted ahead;</li>
 *   <li>for each CONFIG (maxDraft:minNgram:maxNgram) and for pipelining on and off: speculative generation with
 *       {@code new Speculation(maxDraft, minNgram, maxNgram)}; its tokens (which must equal plain generation's), its
 *       {@link Speculation.Stats} and the steps it submitted ahead.</li>
 * </ol>
 * The drafter only sees the prompt passed to {@code generate()} and the tokens drawn since, so the whole workload prompt
 * goes into one {@code generate()} call (as in the timed runs).
 *
 * <p>Output: OUT/check.json, then "CHECK_COMPLETE" as the last line of stdout. judge.py replays the drafter over the
 * plain tokens (drafter_sim.py), requires the replay's counters to equal the engine's for every run (fails closed
 * otherwise), and evaluates the workload's property.
 *
 * <p>Usage: WorkloadCheck GGUF PROMPT_IDS NGEN OUT CONFIG...   (PROMPT_IDS: one token id per line, BOS first)
 */
public final class WorkloadCheck {
    static final long SEED = 18000L;
    static final int[] EOG = {128001, 128008, 128009};

    public static void main(String[] args) throws Exception {
        if (args.length < 5) throw new IllegalArgumentException("usage: WorkloadCheck GGUF PROMPT_IDS NGEN OUT CONFIG...");
        Path gguf = Path.of(args[0]);
        int[] prompt = ids(Path.of(args[1]));
        int ngen = Integer.parseInt(args[2]);
        Path out = Files.createDirectories(Path.of(args[3]));
        var configs = new ArrayList<int[]>();
        for (int i = 4; i < args.length; i++) {
            String[] p = args[i].split(":");
            if (p.length != 3) throw new IllegalArgumentException("CONFIG is maxDraft:minNgram:maxNgram: " + args[i]);
            int[] c = {Integer.parseInt(p[0]), Integer.parseInt(p[1]), Integer.parseInt(p[2])};
            new Speculation(c[0], c[1], c[2]);   // the record's own checks, before any GPU work
            configs.add(c);
        }
        var r = new LinkedHashMap<String, Object>();
        r.put("tool", "WorkloadCheck (Phase 4 untimed property check; no timing recorded)");
        r.put("depth", prompt.length);
        r.put("ngen", ngen);
        r.put("seed", SEED);
        r.put("temperature", 0);
        r.put("prompt_ids_sha256", sha(prompt));
        r.put("java", System.getProperty("java.version"));
        var props = new LinkedHashMap<String, Object>();
        for (String k : System.getProperties().stringPropertyNames())
            if (k.startsWith("expresso.") || k.startsWith("dynamismlkernels.")) props.put(k, System.getProperty(k));
        r.put("properties", props);
        try (var model = LlamaModel.open(gguf, prompt.length + ngen + 64, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
            r.put("numeric_mode", model.numericMode().name());
            r.put("pipelining_default", model.pipelinesGenerate());
            int[] plain;
            try (var s = model.session()) {
                plain = s.generate(prompt, ngen, 0.0, SEED);
                r.put("plain_ahead_steps", aheadSteps(s));
            }
            r.put("plain_tokens", plain);
            r.put("plain_n", plain.length);
            r.put("plain_tokens_sha256", sha(plain));
            int eog = 0;
            for (int t : plain) for (int e : EOG) if (t == e) eog++;
            r.put("plain_eog", eog);
            var runs = new ArrayList<Object>();
            boolean allIdentical = true;
            try {
                for (int[] c : configs) {
                    for (boolean pipelined : new boolean[] {true, false}) {
                        model.pipelineGenerate(pipelined);
                        var run = new LinkedHashMap<String, Object>();
                        run.put("config", c);
                        run.put("pipelined", pipelined);
                        try (var s = model.session()) {
                            int[] spec = s.generate(prompt, ngen, 0.0, SEED, new Speculation(c[0], c[1], c[2]));
                            var st = s.lastSpeculation();
                            boolean same = java.util.Arrays.equals(plain, spec);
                            allIdentical &= same;
                            run.put("tokens_identical", same);
                            run.put("n", spec.length);
                            run.put("verifyPasses", st.verifyPasses());
                            run.put("drafted", st.drafted());
                            run.put("accepted", st.accepted());
                            run.put("ahead_steps", aheadSteps(s));
                            if (!same) run.put("tokens", spec);
                        }
                        runs.add(run);
                    }
                }
            } finally {
                model.pipelineGenerate(true);
            }
            r.put("runs", runs);
            r.put("all_identical", allIdentical);
        }
        Files.writeString(out.resolve("check.json"), json(r) + "\n");
        System.out.println("CHECK_COMPLETE");
    }

    /** LlamaModel.Session.stepsSubmittedAhead (package-private test hook), by reflection as QualRun reads it; -1 if absent. */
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
        var v = new ArrayList<Integer>();
        for (String l : Files.readAllLines(p)) if (!l.isBlank()) v.add(Integer.parseInt(l.trim()));
        int[] a = new int[v.size()];
        for (int i = 0; i < a.length; i++) a[i] = v.get(i);
        return a;
    }

    /** SHA-256 hex of the ids as "a,b,c" (UTF-8): the qualification campaign's id hash. */
    static String sha(int[] t) throws Exception {
        var sb = new StringBuilder();
        for (int i = 0; i < t.length; i++) sb.append(i > 0 ? "," : "").append(t[i]);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(sb.toString().getBytes(StandardCharsets.UTF_8)));
    }

    static String json(Object v) {
        if (v instanceof Map<?, ?> m) {
            var sb = new StringBuilder("{");
            for (var e : m.entrySet()) {
                if (sb.length() > 1) sb.append(",\n ");
                sb.append(str(String.valueOf(e.getKey()))).append(": ").append(json(e.getValue()));
            }
            return sb.append('}').toString();
        }
        if (v instanceof List<?> l) {
            var sb = new StringBuilder("[");
            for (int i = 0; i < l.size(); i++) sb.append(i > 0 ? ",\n  " : "").append(json(l.get(i)));
            return sb.append(']').toString();
        }
        if (v instanceof int[] a) {
            var sb = new StringBuilder("[");
            for (int i = 0; i < a.length; i++) sb.append(i > 0 ? "," : "").append(a[i]);
            return sb.append(']').toString();
        }
        if (v instanceof Boolean || v instanceof Number) return v.toString();
        return str(String.valueOf(v));
    }

    static String str(String s) {
        var sb = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                default -> {
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                    else sb.append(c);
                }
            }
        }
        return sb.append('"').toString();
    }
}
