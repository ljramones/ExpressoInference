import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.TreeMap;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LogitBias;

/**
 * Phase 3 route check (Larry, 2026-12-14 23:22, item 2a). UNTIMED: one process, one depth, the numeric mode of
 * -Dexpresso.numeric. It reports which kernel routes the decode steps actually take:
 * <ol>
 *   <li>the route state of every DynamisMLKernels object MetalGraph holds, read by reflection after the steps: Norms
 *       (fastRoute), QuantizedGemm (skinny1Route, skinny1Geometry, upgate, fusedQ4k, packedSingle), DecodeAttention
 *       (kernels), and the engine's own layer counts (fusedQkvLayers, singleRowQkvLayers, foldedLayers). A member the
 *       arm's build doesn't have is reported "absent";</li>
 *   <li>the raw dispatch labels (digits kept) of every step of one profiled generate() of STEPS tokens after an
 *       unprofiled prefill of DEPTH tokens (truncated to DEPTH - 1, as BenchRun's profiled cycle), counted per step;
 *       every step's route labels (all but STEP_VARIANT) must be the same (else "steps_identical": false).</li>
 * </ol>
 * -Droute.eog=mask: the profiled generate() takes QualRun's end-of-generation mask (LogitBias.mask of 128001, 128008,
 * 128009), the path of the qualification's references under --ei-eog mask; default: no bias.
 * Usage: java -cp ARM_JAR:RUNTIME:CLASSES RouteCheck GGUF DEPTH STEPS OUT.json
 */
public final class RouteCheck {
    /** The one label a step may have or lack by its submission (pipelined or not): the device-side token gather. */
    static final String STEP_VARIANT = "embed/embedding";
    private static final List<String> CLASSES = List.of("Norms", "QuantizedGemm", "DecodeAttention", "AttentionF16", "PrefillAttention");
    private static final List<String> METHODS = List.of("fastRoute", "skinny1Route", "skinny1Geometry", "kernels");
    private static final List<String> FIELDS = List.of("upgate", "fusedQ4k", "packedSingle", "fast", "skinny1", "skinny1Geometry", "kernels", "supported");

    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]);
        int depth = Integer.parseInt(args[1]), steps = Integer.parseInt(args[2]);
        Path out = Path.of(args[3]);
        var r = new LinkedHashMap<String, Object>();
        r.put("depth", depth);
        r.put("steps", steps);
        var props = new TreeMap<String, Object>();
        for (String k : System.getProperties().stringPropertyNames())
            if (k.startsWith("expresso.") || k.startsWith("dynamismlkernels.") || k.startsWith("route.")) props.put(k, System.getProperty(k));
        r.put("properties", props);
        var rnd = new SplittableRandom(4242);
        int[] prompt = new int[depth];
        prompt[0] = 128000;
        for (int i = 1; i < depth; i++) prompt[i] = 1000 + rnd.nextInt(20000);
        try (var model = LlamaModel.open(gguf, depth + 2 * steps, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
             var session = model.session()) {
            r.put("numeric_mode", model.numericMode().name());
            session.generate(prompt, 1, 0.0, 7L);                       // unprofiled prefill
            session.truncate(depth - 1);
            String eog = System.getProperty("route.eog", "stop");
            if (!eog.equals("stop") && !eog.equals("mask")) throw new IllegalArgumentException("route.eog must be stop or mask: " + eog);
            r.put("eog", eog);
            LogitBias bias = null;
            if (eog.equals("mask")) {
                var m = new java.util.BitSet();
                for (int t : new int[] {128001, 128008, 128009}) m.set(t);
                bias = LogitBias.mask(m);
            }
            model.profileDispatches(true);
            if (bias == null) session.generate(new int[] {prompt[depth - 1]}, steps, 0.0, 7L);
            else session.generate(new int[] {prompt[depth - 1]}, steps, 0.0, 7L, bias);
            model.profileDispatches(false);
            var perStep = new ArrayList<Map<String, Integer>>();
            for (var step : session.lastGeneration().stepDispatches()) {
                var c = new TreeMap<String, Integer>();
                for (var d : step) c.merge(d.label(), 1, Integer::sum);
                perStep.add(c);
            }
            r.put("profiled_steps", perStep.size());
            // 2026-12-15 00:15 (after the first run): a step's ROUTE labels are its labels without STEP_VARIANT
            // ("embed/embedding", the device-side token gather that only a pipelined step has: the first step and a step that
            // takes a new KV page, every 64 tokens, run unpipelined without it, LlamaModel's rule 1). The reference is the most
            // common route-label set; every step must equal it. The steps with the gather are counted, not judged.
            var routeSteps = new ArrayList<Map<String, Integer>>();
            int embedSteps = 0;
            for (var c : perStep) {
                var m = new TreeMap<String, Integer>(c);
                if (m.remove(STEP_VARIANT) != null) embedSteps++;
                routeSteps.add(m);
            }
            var counts = new LinkedHashMap<Map<String, Integer>, Integer>();
            for (var m : routeSteps) counts.merge(m, 1, Integer::sum);
            Map<String, Integer> ref = counts.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse(Map.of());
            boolean same = !routeSteps.isEmpty() && counts.size() == 1;
            r.put("steps_identical", same);
            r.put("labels_per_step", ref);
            r.put("labels_step_0", perStep.isEmpty() ? Map.of() : perStep.get(0));
            r.put("embed_steps", embedSteps);
            var differing = new ArrayList<Map<String, Object>>();
            for (int i = 0; i < routeSteps.size(); i++) {
                if (routeSteps.get(i).equals(ref)) continue;
                var diff = new TreeMap<String, Object>();
                var keys = new java.util.TreeSet<String>(routeSteps.get(i).keySet());
                keys.addAll(ref.keySet());
                for (String k : keys) {
                    int x = routeSteps.get(i).getOrDefault(k, 0), y = ref.getOrDefault(k, 0);
                    if (x != y) diff.put(k, x + " (reference: " + y + ")");
                }
                var e = new LinkedHashMap<String, Object>();
                e.put("step", i);
                e.put("diff", diff);
                differing.add(e);
            }
            r.put("steps_differing", differing);
            Field g = LlamaModel.class.getDeclaredField("graph");
            g.setAccessible(true);
            Object graph = g.get(model);
            var state = new TreeMap<String, Object>();
            for (Field f : graph.getClass().getDeclaredFields()) {
                f.setAccessible(true);
                Object v;
                try { v = f.get(graph); } catch (Exception e) { continue; }
                if (v == null) {
                    if (CLASSES.contains(f.getType().getSimpleName())) state.put(f.getName(), "null (" + f.getType().getSimpleName() + ")");
                    continue;
                }
                String cls = v.getClass().getSimpleName();
                if (!CLASSES.contains(cls)) continue;
                var s = new TreeMap<String, Object>();
                s.put("class", cls);
                for (String m : METHODS) s.put(m + "()", call(v, m));
                for (String fn : FIELDS) {
                    Object fv = field(v, fn);
                    if (!"absent".equals(fv)) s.put(fn, fv instanceof Boolean || fv instanceof String || fv instanceof Enum<?> ? fv
                            : fv == null ? "null" : "set (" + fv.getClass().getSimpleName() + ")");
                }
                state.put(f.getName(), s);
            }
            for (String m : List.of("fusedQkvLayers", "singleRowQkvLayers", "foldedLayers")) state.put("graph." + m + "()", call(graph, m));
            r.put("state", state);
        }
        Files.writeString(out, json(r) + "\n");
        System.out.println("route check written: " + out);
    }

    private static Object call(Object o, String name) {
        for (Class<?> c = o.getClass(); c != null; c = c.getSuperclass()) {
            try {
                Method m = c.getDeclaredMethod(name);
                m.setAccessible(true);
                Object v = m.invoke(o);
                return v == null ? "null" : v instanceof Boolean || v instanceof Number ? v : String.valueOf(v);
            } catch (NoSuchMethodException e) {
                // try the superclass
            } catch (Exception e) {
                return "error: " + e;
            }
        }
        return "absent";
    }

    private static Object field(Object o, String name) {
        for (Class<?> c = o.getClass(); c != null; c = c.getSuperclass()) {
            try {
                Field f = c.getDeclaredField(name);
                f.setAccessible(true);
                return f.get(o);
            } catch (NoSuchFieldException e) {
                // try the superclass
            } catch (Exception e) {
                return "error: " + e;
            }
        }
        return "absent";
    }

    private static String json(Object v) {
        if (v == null) return "null";
        if (v instanceof Map<?, ?> m) {
            var sb = new StringBuilder("{");
            for (var e : m.entrySet()) {
                if (sb.length() > 1) sb.append(", ");
                sb.append(str(String.valueOf(e.getKey()))).append(": ").append(json(e.getValue()));
            }
            return sb.append('}').toString();
        }
        if (v instanceof List<?> l) {
            var sb = new StringBuilder("[");
            for (int i = 0; i < l.size(); i++) sb.append(i > 0 ? ", " : "").append(json(l.get(i)));
            return sb.append(']').toString();
        }
        if (v instanceof Boolean || v instanceof Number) return String.valueOf(v);
        return str(String.valueOf(v));
    }

    private static String str(String s) {
        return '"' + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n") + '"';
    }

    static { Locale.setDefault(Locale.ROOT); }
}
