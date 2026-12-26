import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * The route probe QualRun uses (Larry, 2026-12-14 23:22: the qualification driver records the routes of every run and
 * fails closed if an expected fast route did not run). The same reading as the route check
 * ({@code ../route-check-2026-12-14/RouteCheck.java}: the same keys and the same values):
 * <ol>
 *   <li>{@link #state}: the route state of every DynamisMLKernels object MetalGraph holds, read by reflection (no GPU
 *       work): Norms (fastRoute), QuantizedGemm (skinny1Route, skinny1Geometry, upgate, fusedQ4k, packedSingle),
 *       DecodeAttention (kernels), and the engine's own layer counts (fusedQkvLayers, singleRowQkvLayers, foldedLayers).
 *       A method the arm's build doesn't have reads "absent"; a field it doesn't have is left out (as RouteCheck);</li>
 *   <li>{@link #labels}: the raw dispatch labels (digits kept) of every step of one profiled generate(), counted per
 *       step; steps 2.. must all have the same counts. Only the untimed reference processes profile.</li>
 * </ol>
 */
final class RouteProbe {
    /** The profiled cycle's length (RouteCheck's STEPS; campaign.py's ROUTE_STEPS). */
    static final int STEPS = 32;
    private static final List<String> CLASSES = List.of("Norms", "QuantizedGemm", "DecodeAttention", "AttentionF16", "PrefillAttention");
    private static final List<String> METHODS = List.of("fastRoute", "skinny1Route", "skinny1Geometry", "kernels");
    private static final List<String> FIELDS = List.of("upgate", "fusedQ4k", "packedSingle", "fast", "skinny1", "skinny1Geometry", "kernels", "supported");

    /** JSON text that QualRun writes as it is. */
    record Json(String text) {}

    private RouteProbe() {}

    /** The route state (RouteCheck's "state" map); {"error": ...} if the graph can't be read (the campaign fails it). */
    static Json state(LlamaModel model) {
        try {
            Field g = LlamaModel.class.getDeclaredField("graph");
            g.setAccessible(true);
            Object graph = g.get(model);
            var state = new TreeMap<String, Object>();
            for (Field f : graph.getClass().getDeclaredFields()) {
                Object v;
                try {
                    f.setAccessible(true);
                    v = f.get(graph);
                } catch (Exception e) {
                    continue;
                }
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
            return new Json(json(state));
        } catch (ReflectiveOperationException | RuntimeException e) {
            return new Json(json(Map.of("error", String.valueOf(e))));
        }
    }

    /** The one label a step may have or lack by its submission (pipelined or not): the device-side token gather. */
    static final String STEP_VARIANT = "embed/embedding";

    /**
     * The per-step dispatch label counts of a profiled generate() into r: route_profiled_steps, route_labels_per_step
     * (step 2's counts, as RouteCheck's labels_per_step), route_labels_step_0 and route_labels_steps_identical (steps 2..
     * all equal to step 2). Returns true only if they are identical and there are exactly {@link #STEPS} steps.
     */
    static boolean labels(LlamaModel.GenerationTiming t, Map<String, Object> r) {
        var perStep = new ArrayList<Map<String, Integer>>();
        for (var step : t.stepDispatches()) {
            var c = new TreeMap<String, Integer>();
            for (var d : step) c.merge(String.valueOf(d.label()), 1, Integer::sum);
            perStep.add(c);
        }
        // 2026-12-15 00:15 (the lead, after the route check's first run): a step's ROUTE labels are its labels without
        // STEP_VARIANT ("embed/embedding", the device-side token gather that only a pipelined step has; the first step and a
        // step that takes a new KV page, every 64 tokens, run unpipelined without it). The reference is the most common
        // route-label set, and every step must equal it. The steps with the gather are counted, not judged.
        var routeSteps = new ArrayList<Map<String, Integer>>();
        int embedSteps = 0;
        for (var c : perStep) {
            var m = new TreeMap<String, Integer>(c);
            if (m.remove(STEP_VARIANT) != null) embedSteps++;
            routeSteps.add(m);
        }
        var counts = new java.util.LinkedHashMap<Map<String, Integer>, Integer>();
        for (var m : routeSteps) counts.merge(m, 1, Integer::sum);
        Map<String, Integer> ref = counts.entrySet().stream().max(Map.Entry.comparingByValue()).map(Map.Entry::getKey).orElse(Map.of());
        boolean same = !routeSteps.isEmpty() && counts.size() == 1;
        r.put("route_profiled_steps", perStep.size());
        r.put("route_labels_steps_identical", same);
        r.put("route_labels_per_step", new Json(json(ref)));
        r.put("route_labels_step_0", new Json(json(perStep.isEmpty() ? Map.of() : perStep.get(0))));
        r.put("route_embed_steps", embedSteps);
        return same && perStep.size() == STEPS;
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

    static String json(Object v) {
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
        boolean nonFinite = v instanceof Double d && !Double.isFinite(d) || v instanceof Float x && !Float.isFinite(x);
        if (v instanceof Boolean || v instanceof Number && !nonFinite) return String.valueOf(v);
        return str(String.valueOf(v));
    }

    private static String str(String s) {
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
