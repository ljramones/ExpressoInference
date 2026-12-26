import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * The prompt-processing discrepancy (the maintainer, 2026-12-15, item 2): one fresh process, one build, one method, one depth.
 * The same source is compiled against each build (the 2b build p3-2b and the qualified build p3-final); both have the
 * calls used here. Both methods open the model as their originals do: FP16 reconstruction ("direct" in BenchRun), default
 * numeric mode, capacity = depth + 128, the qualification's prompt ids (qualification/prompts/DEPTH/ids.txt).
 * <ul>
 *   <li>{@code bench}: Phase 2b's prompt benchmark, as bench/BenchRun.java times it: an untimed warm-up (prefill of the
 *       first min(depth, 512) ids, one decode, truncate(0)), then ONE timed {@code session.prefill(prompt)}.</li>
 *   <li>{@code ttft}: the qualification's request path, as QualRun times it: from an empty session with no warm-up, ONE
 *       {@code session.generate(prompt, 128, 0.0, 18000)}; time to first token = lastGeneration().timeToFirstTokenNs().</li>
 * </ul>
 * Both report the prompt rate as depth / time. Also recorded: open_ms and the engine's load breakdown (loadTimes()).
 * Usage: java -cp ARM_JAR:RUNTIME:CLASSES PromptAB GGUF IDS_TXT DEPTH bench|ttft OUT.json
 */
public final class PromptAB {
    static final int NGEN = 128;
    static final long SEED = 18000L;   // QualRun's

    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]), idsFile = Path.of(args[1]), out = Path.of(args[4]);
        int depth = Integer.parseInt(args[2]);
        String method = args[3];
        if (!method.equals("bench") && !method.equals("ttft")) throw new IllegalArgumentException("method must be bench or ttft");
        int[] all = ids(idsFile);
        if (all.length < depth) throw new IllegalArgumentException("prompt file holds " + all.length + " ids, need " + depth);
        int[] prompt = Arrays.copyOf(all, depth);
        var r = new LinkedHashMap<String, Object>();
        r.put("method", method);
        r.put("depth", depth);
        r.put("prompt_sha256", sha(prompt));
        var props = new TreeMap<String, Object>();
        for (String k : System.getProperties().stringPropertyNames())
            if (k.startsWith("expresso.") || k.startsWith("dynamismlkernels.")) props.put(k, System.getProperty(k));
        r.put("properties", props);
        long opening = System.nanoTime();
        try (var model = LlamaModel.open(gguf, depth + NGEN, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
            r.put("open_ms", (System.nanoTime() - opening) / 1e6);
            var load = model.loadTimes();
            r.put("load_total_ms", load.totalReadyNs() / 1e6);
            r.put("load_repack_ms", load.matrixRepackNs() / 1e6);
            r.put("load_upload_ms", load.uploadAndWaitNs() / 1e6);
            r.put("load_open_validate_ms", load.ggufOpenAndValidationNs() / 1e6);
            try (var session = model.session()) {
                if (method.equals("bench")) {
                    session.prefill(Arrays.copyOf(prompt, Math.min(depth, 512)));
                    session.decode(prompt[Math.min(depth, 512)]);
                    session.truncate(0);
                    long start = System.nanoTime();
                    session.prefill(prompt);
                    long ns = System.nanoTime() - start;
                    r.put("prompt_ms", ns / 1e6);
                } else {
                    long start = System.nanoTime();
                    int[] tokens = session.generate(prompt, NGEN, 0.0, SEED);
                    long call = System.nanoTime() - start;
                    long ttft = session.lastGeneration().timeToFirstTokenNs();
                    r.put("prompt_ms", ttft / 1e6);
                    r.put("call_ms", call / 1e6);
                    r.put("gen_tokens", tokens.length);
                    r.put("tokens_sha256", sha(tokens));
                }
                r.put("prompt_tok_s", depth / ((double) r.get("prompt_ms") / 1e3));
            }
        }
        Files.writeString(out, json(r) + "\n");
        System.out.println("PROMPTAB_COMPLETE " + method + " " + depth + " " + r.get("prompt_ms"));
    }

    static int[] ids(Path p) throws Exception {
        var v = new ArrayList<Integer>();
        for (String l : Files.readAllLines(p)) if (!l.isBlank()) v.add(Integer.parseInt(l.trim()));
        int[] a = new int[v.size()];
        for (int i = 0; i < a.length; i++) a[i] = v.get(i);
        return a;
    }

    static String sha(int[] a) throws Exception {
        var md = MessageDigest.getInstance("SHA-256");
        for (int x : a) md.update(new byte[] {(byte) (x >>> 24), (byte) (x >>> 16), (byte) (x >>> 8), (byte) x});
        var sb = new StringBuilder();
        for (byte b : md.digest()) sb.append(String.format("%02x", b));
        return sb.toString();
    }

    static String json(Object v) {
        if (v instanceof Map<?, ?> m) {
            var sb = new StringBuilder("{");
            for (var e : m.entrySet()) {
                if (sb.length() > 1) sb.append(", ");
                sb.append('"').append(e.getKey()).append("\": ").append(json(e.getValue()));
            }
            return sb.append('}').toString();
        }
        if (v instanceof Number || v instanceof Boolean) return String.valueOf(v);
        return '"' + String.valueOf(v).replace("\\", "\\\\").replace("\"", "\\\"") + '"';
    }

    static { Locale.setDefault(Locale.ROOT); }
}
