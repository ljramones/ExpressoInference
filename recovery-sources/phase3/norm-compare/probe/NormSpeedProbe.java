package org.dynamisengine.nn.gpu.primitives;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.BindingLayout;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuReadback;
import org.dynamisengine.gpu.api.compute.GpuSubmission;
import org.dynamisengine.gpu.api.compute.KernelBundle;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * Phase 3 norm-compare (the maintainer, 2026-12-13), opt-in: the speed of the engine's RMS norm at decode, m = 1,
 * D = 4096, FP16 in and out, FP32 weight ({@link Norms} RMS as {@code MetalGraph} encodes it, eps 1e-5), against
 * llama.cpp's fused {@code kernel_rms_norm_mul_f32_4} (phase3/norm-compare/llama). Unprofiled unless a cell says so.
 * <ul>
 *   <li>{@link #check} (the build gap; no timing): Norms against its CPU reference in both modes (fast exact: bit for bit
 *       against a Java emulation of the contract's fixed tree, fl(1/n) mean and {@link Norms#fixedRsqrt}; default: the
 *       contract's bound against {@link Norms#exact}, and the bits against the emulation with a correctly rounded
 *       rsqrt, reported). Then the hand MSL prototypes ({@code normspeed/norm_speed_hand.metal}, test resources) against
 *       Norms' own output: they must be bit-identical in both modes, four trials. The copy floor must copy.
 *   <li>{@link #speed} (a timing window): every arm in three ways: one call per encoder, encoders back to back
 *       ({@code single}); chains of N dependent calls per encoder, the output of each the input of the next (ping-pong
 *       between two buffers; {@code chain64}, {@code chain512}); and a profiled chain of 64 ({@code profiled}: the
 *       engine's profiled cycle measures this way, each dispatch in its own Metal encoder). Timing as
 *       {@link CacheBoundaryProbe}: encoders recorded first, then submitted back to back (at least 0.3 s), mean per
 *       call, median of 3, repeated until two measurements agree within 1% (at most 8); the first timed cell is
 *       measured twice and its first result discarded. Each cell also reports the command buffers' GPU time per call
 *       ({@link GpuSubmission#gpuTime}), which excludes host submission; {@code marginal} is the per-call cost from
 *       chain64 to chain512, which removes the per-encoder cost.
 * </ul>
 * Arms: {@code dmk-default} (Norms, default mode), {@code dmk-fast-exact} (Norms, fast exact mode), the hand
 * prototypes {@code hand-tree1}, {@code hand-fast256}, {@code hand-simd32} (default mode; same bits as dmk-default),
 * and the floors {@code floor-copy} (y = x, Norms' loop shape) and {@code floor-empty} (an empty kernel).
 * Properties: {@code phase3.normSpeed=true} (required), {@code phase3.normSpeed.out} (a directory for the report and
 * JSON lines), {@code phase3.normSpeed.tag} (the run's name, default {@code run}), {@code phase3.normSpeed.hands}
 * (false drops the prototype arms; default true), {@code phase3.normSpeed.chains} (default {@code 64,512}). Run with
 * {@code -Dcompute.metal.required=true -Dtest=NormSpeedProbe#check} or {@code #speed}.
 */
@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
@EnabledIfSystemProperty(named = "phase3.normSpeed", matches = "true")
class NormSpeedProbe {
    static final Duration WAIT = Duration.ofSeconds(120);
    static final int D = 4096;
    static final float EPS = 1e-5f;   // llama.attention.layer_norm_rms_epsilon of Llama 3.1 8B
    static final int PARAM_BYTES = 16;
    static final String SOURCE = "normspeed/norm_speed_hand.metal";
    /** An FP16 NaN pattern no kernel writes: an output a kernel left unwritten can't match. */
    static final int UNWRITTEN = 0x7C017C01;
    GpuDevice device;

    @BeforeEach void open() { device = new org.dynamisengine.gpu.metal.MetalProvider().adapters().getFirst().open(); }
    @AfterEach void close() { device.close(); }

    GpuBuffer buffer(long bytes) {
        return device.allocate(new BufferDescriptor(Math.max(4, (bytes + 3) & ~3L),
                EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }

    // --- subjects ----------------------------------------------------------------------------------------------------

    /** A hand kernel of norm_speed_hand.metal; {@code norm}: a norm prototype, bit-checked against Norms. */
    record Hand(String name, String entry, int threads, boolean norm, boolean shuffles, String what) {}

    static final List<Hand> HANDS = List.of(
            new Hand("hand-tree1", "ns_tree1", 256, true, true, "Norms' loops, the same tree in 1 barrier (11 shipped)"),
            new Hand("hand-fast256", "ns_fast256", 256, true, true, "same mapping, all loads first, x and w in registers, 1-barrier tree"),
            new Hand("hand-simd32", "ns_simd32", 32, true, true, "one simdgroup, 8 partials per lane, half4 loads, no barrier"),
            new Hand("floor-copy", "ns_copy", 256, false, false, "y = x with Norms' loop shape (dispatch + one memory pass)"),
            new Hand("floor-empty", "ns_empty", 256, false, false, "an empty kernel (the dispatch floor)"));

    static String source() {
        try (InputStream in = NormSpeedProbe.class.getResourceAsStream(SOURCE)) {
            if (in == null) throw new IllegalStateException("test resource missing: " + SOURCE + " (run phase3/norm-compare/install.sh)");
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The hand kernel's pipeline through DynamisGPU's own path (the shipped kernels' compile options). */
    GpuComputePipeline pipeline(Hand h, boolean reproducible) {
        String text = (reproducible ? "#define NS_REPRODUCIBLE 1\n" : "") + source();
        var executables = new EnumMap<Backend, KernelBundle.Executable>(Backend.class);
        executables.put(Backend.METAL, new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE, text.getBytes(StandardCharsets.UTF_8)));
        var bundle = new KernelBundle("phase3.normspeed." + h.entry() + (reproducible ? ".repro" : ""), "test", executables);
        var layout = new BindingLayout(List.of(new BindingLayout.BufferBinding(0, Access.READ, 2L * D),
                new BindingLayout.BufferBinding(1, Access.READ, 4L * D),
                new BindingLayout.BufferBinding(2, Access.WRITE, 2L * D)), PARAM_BYTES);
        return device.pipeline(new PipelineDescriptor(bundle, h.entry(), layout, new Dimensions(h.threads(), 1, 1), Map.of(),
                Set.of(GpuCapabilities.FP32, GpuCapabilities.FP16), h.shuffles() ? Set.of(GpuCapabilities.SUBGROUP_SHUFFLE) : Set.of()));
    }

    /** NormSpeedParams: n, eps, fl(1/n) (as Norms passes invN), pad. */
    static byte[] params() {
        return ByteBuffer.allocate(PARAM_BYTES).order(ByteOrder.LITTLE_ENDIAN).putInt(D).putFloat(EPS).putFloat(1f / D).putInt(0).array();
    }

    /** One call of a subject: x in, y out (FP16, D values each); the weight is bound by the subject. */
    interface Call { void encode(GpuCommandEncoder e, GpuBuffer x, GpuBuffer y); }

    record Arm(String name, String what, Call call) {}

    static Call normsCall(Norms norms, GpuBuffer w) {
        var shape = Norms.Shape.of(1, D, EPS);
        return (e, x, y) -> norms.encode(e, Norms.Kind.RMS, x, null, null, w, null, y, shape);
    }

    static Call handCall(GpuComputePipeline p, String name, GpuBuffer w) {
        byte[] prm = params();
        var groups = new Dimensions(1, 1, 1);
        return (e, x, y) -> e.dispatch(p, Map.of(0, x, 1, w, 2, y), prm, groups, "phase3.normspeed." + name);
    }

    static Norms norms(GpuDevice device, boolean reproducible) {
        return new KitOptions(reproducible, false).call(() -> Norms.create(device, Precision.FP16, Precision.FP16));
    }

    static String limits(GpuComputePipeline p) {
        var l = p.limits();
        return l.maxThreads() + " threads, width " + l.executionWidth() + ", group memory " + l.groupSharedBytes();
    }

    // --- data and the CPU reference ----------------------------------------------------------------------------------

    record Trial(String name, short[] x, float[] w) {
        float[] v() {
            float[] f = new float[x.length];
            for (int i = 0; i < f.length; i++) f[i] = Float.float16ToFloat(x[i]);
            return f;
        }
    }

    static short f16(double v) { return Float.floatToFloat16((float) v); }

    static List<Trial> trials() {
        var list = new ArrayList<Trial>();
        var r = new SplittableRandom(4096);
        short[] x = new short[D];
        float[] w = new float[D];
        // activations ~ N(0, 1), weights in [0.5, 1.5)
        for (int i = 0; i < D; i++) { x[i] = f16(r.nextGaussian()); w[i] = (float) (0.5 + r.nextDouble()); }
        list.add(new Trial("gaussian", x, w));
        // wide range: magnitudes 2^-14 .. 2^15 of both signs, signed zeros, FP16 subnormals; weights in (-2, 2)
        x = new short[D];
        w = new float[D];
        for (int i = 0; i < D; i++) {
            int c = r.nextInt(16);
            if (c == 0) x[i] = 0;
            else if (c == 1) x[i] = (short) 0x8000;
            else if (c == 2) x[i] = (short) (r.nextInt(1, 0x400) | (r.nextBoolean() ? 0x8000 : 0));
            else x[i] = f16((r.nextBoolean() ? -1 : 1) * Math.scalb(1.0 + r.nextDouble(), r.nextInt(-14, 15)));
            w[i] = (float) (r.nextDouble() * 4 - 2);
        }
        list.add(new Trial("wide", x, w));
        // tiny: N(0, 1e-3), so the mean square (~1e-6) is below eps (1e-5); weights in [0.5, 1.5)
        x = new short[D];
        w = new float[D];
        for (int i = 0; i < D; i++) { x[i] = f16(1e-3 * r.nextGaussian()); w[i] = (float) (0.5 + r.nextDouble()); }
        list.add(new Trial("tiny", x, w));
        // residual-stream-like: N(0, 0.05) with 1 in 256 outliers of 10 .. 40; weights N(0.25, 0.1)
        x = new short[D];
        w = new float[D];
        for (int i = 0; i < D; i++) {
            x[i] = r.nextInt(256) == 0 ? f16((r.nextBoolean() ? -1 : 1) * (10 + 30 * r.nextDouble())) : f16(0.05 * r.nextGaussian());
            w[i] = (float) (0.25 + 0.1 * r.nextGaussian());
        }
        list.add(new Trial("outliers", x, w));
        return list;
    }

    /** The fixed tree's sum of squares, operation for operation (Java float arithmetic: every operation rounded). */
    static float treeSumOfSquares(float[] v) {
        float[] red = new float[256];
        for (int c = 0; c < 256; c++) {
            float p = 0f;
            for (int j = c; j < v.length; j += 256) p = p + v[j] * v[j];
            red[c] = p;
        }
        for (int k = 128; k >= 1; k >>= 1) for (int c = 0; c < k; c++) red[c] = red[c] + red[c + k];
        return red[0];
    }

    /**
     * The contract's output, emulated: fast exact exactly (fl(1/n) mean, fixedRsqrt); default with a correctly rounded
     * rsqrt (up to double rounding) in place of the device's, so a rare 1-ulp FP16 difference is expected there.
     */
    static short[] emulate(Trial t, boolean reproducible) {
        float[] v = t.v();
        float s = treeSumOfSquares(v);
        float mean = reproducible ? s * (1f / v.length) : s / (float) v.length;
        float inv = reproducible ? Norms.fixedRsqrt(mean + EPS) : (float) (1.0 / Math.sqrt((double) (mean + EPS)));
        short[] y = new short[v.length];
        for (int j = 0; j < v.length; j++) y[j] = Float.floatToFloat16(v[j] * inv * t.w()[j]);
        return y;
    }

    static byte[] halfBytes(short[] h) {
        var b = ByteBuffer.allocate(2 * h.length).order(ByteOrder.LITTLE_ENDIAN);
        for (short s : h) b.putShort(s);
        return b.array();
    }

    static byte[] floatBytes(float[] f) {
        var b = ByteBuffer.allocate(4 * f.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : f) b.putFloat(v);
        return b.array();
    }

    static short[] halves(byte[] bytes) {
        var b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        short[] h = new short[D];
        for (int i = 0; i < D; i++) h[i] = b.getShort(2 * i);
        return h;
    }

    /** FP16 bits as an ordered integer (sign-magnitude to two's complement), for ulp distances. */
    static int ordered(short h) { int m = h & 0x7FFF; return (h & 0x8000) != 0 ? -m : m; }

    record Diff(int count, int maxUlp, String first) {}

    static Diff diff(short[] expected, short[] actual) {
        int count = 0, maxUlp = 0;
        String first = "-";
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] == actual[i]) continue;
            maxUlp = Math.max(maxUlp, Math.abs(ordered(expected[i]) - ordered(actual[i])));
            if (count++ == 0) first = String.format(Locale.ROOT, "element %d: expected %04x (%s), got %04x (%s)", i, expected[i] & 0xFFFF,
                    Float.float16ToFloat(expected[i]), actual[i] & 0xFFFF, Float.float16ToFloat(actual[i]));
        }
        return new Diff(count, maxUlp, first);
    }

    /**
     * Elements outside Norms' contract: |y - exact| <= (8 + n 2^-8) 2^-24 |w| |v| inv, plus one rounding to half
     * (2^-11 relative, 2^-25 absolute below the FP16 normal range).
     */
    static int contractViolations(Trial t, short[] y, StringBuilder firstOut) {
        float[] v = t.v();
        double[] exact = Norms.exact(Norms.Kind.RMS, v, 0, D, t.w(), null, EPS);
        double ss = 0;
        for (float f : v) ss += (double) f * f;
        double inv = 1 / Math.sqrt(ss / D + EPS);
        int bad = 0;
        for (int j = 0; j < D; j++) {
            double c1 = (8 + D / 256.0) * 0x1p-24 * Math.abs(t.w()[j]) * Math.abs(v[j]) * inv;
            double bound = c1 + 0x1p-11 * (Math.abs(exact[j]) + c1) + 0x1p-25;
            double got = Float.float16ToFloat(y[j]);
            if (!(Math.abs(got - exact[j]) <= bound)) {
                if (bad++ == 0) firstOut.append(String.format(Locale.ROOT, "element %d: got %s, exact %s, bound %s", j, got, exact[j], bound));
            }
        }
        return bad;
    }

    // --- check (build gap) -------------------------------------------------------------------------------------------

    @Test void check() {
        var report = new StringBuilder("NORM-CHECK subject | mode | trial | result\n");
        var pipes = new StringBuilder("NORM-CHECK pipelines (max threads per group, width, group memory)\n");
        var dmkFailures = new ArrayList<String>();
        var handFailures = new ArrayList<String>();
        var trials = trials();
        try (Norms fast = norms(device, false); Norms repro = norms(device, true)) {
            // every hand pipeline, both modes for the norm prototypes
            var hp = new LinkedHashMap<String, GpuComputePipeline>();
            for (var h : HANDS) {
                for (boolean r : h.norm() ? new boolean[] {false, true} : new boolean[] {false}) {
                    String key = h.name() + "/" + (r ? "fast-exact" : "default");
                    try {
                        var p = pipeline(h, r);
                        hp.put(key, p);
                        pipes.append(key).append(" | ").append(limits(p)).append('\n');
                        if (p.limits().executionWidth() != 32) handFailures.add(key + ": execution width " + p.limits().executionWidth() + ", not 32");
                    } catch (RuntimeException ex) {
                        pipes.append(key).append(" | COMPILE FAILED: ").append(ex.getMessage()).append('\n');
                        handFailures.add(key + " does not compile: " + ex.getMessage());
                    }
                }
            }
            for (var trial : trials) {
                for (boolean r : new boolean[] {false, true}) {
                    String mode = r ? "fast-exact" : "default";
                    var outs = new LinkedHashMap<String, GpuBuffer>();
                    try (var gx = buffer(2L * D); var gw = buffer(4L * D)) {
                        outs.put("dmk", buffer(2L * D));
                        for (var key : hp.keySet()) if (key.endsWith("/" + mode) || (!r && key.startsWith("floor-"))) outs.put(key, buffer(2L * D));
                        var rb = new LinkedHashMap<String, GpuReadback>();
                        try (var e = device.encoder()) {
                            e.upload(gx, halfBytes(trial.x()));
                            e.upload(gw, floatBytes(trial.w()));
                            for (var o : outs.values()) e.fill(o, UNWRITTEN);
                            normsCall(r ? repro : fast, gw).encode(e, gx, outs.get("dmk"));
                            for (var en : outs.entrySet()) {
                                if (en.getKey().equals("dmk")) continue;
                                handCall(hp.get(en.getKey()), en.getKey(), gw).encode(e, gx, en.getValue());
                            }
                            for (var en : outs.entrySet()) rb.put(en.getKey(), e.download(en.getValue()));
                            try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
                        }
                        short[] dmk = halves(rb.get("dmk").bytes());
                        // Norms against the contract
                        var de = diff(emulate(trial, r), dmk);
                        var first = new StringBuilder();
                        int over = contractViolations(trial, dmk, first);
                        report.append(String.format(Locale.ROOT, "dmk | %s | %s | vs emulated tree: %d differ (max %d ulp)%s; outside the contract bound: %d%s%n",
                                mode, trial.name(), de.count(), de.maxUlp(), de.count() > 0 ? " [" + de.first() + "]" : "", over,
                                over > 0 ? " [" + first + "]" : ""));
                        if (r && de.count() != 0) dmkFailures.add("fast exact, " + trial.name() + ": " + de.count() + " differ from the emulated contract; " + de.first());
                        if (!r && de.maxUlp() > 1) dmkFailures.add("default, " + trial.name() + ": " + de.maxUlp() + " ulp from the emulated tree (expected <= 1)");
                        if (over != 0) dmkFailures.add(mode + ", " + trial.name() + ": " + over + " outside the contract bound; " + first);
                        // the hand kernels against Norms' own bits (the copy floor against x)
                        for (var en : outs.entrySet()) {
                            if (en.getKey().equals("dmk")) continue;
                            short[] got = halves(rb.get(en.getKey()).bytes());
                            boolean copy = en.getKey().startsWith("floor-copy");
                            if (en.getKey().startsWith("floor-empty")) continue;
                            var d = diff(copy ? trial.x() : dmk, got);
                            report.append(String.format(Locale.ROOT, "%s | %s | %s | vs %s: %d differ%s%n", en.getKey(), mode, trial.name(),
                                    copy ? "x" : "Norms", d.count(), d.count() > 0 ? " [" + d.first() + "]" : ""));
                            if (d.count() != 0) handFailures.add(en.getKey() + ", " + trial.name() + ": " + d.count() + " differ; " + d.first());
                        }
                    } finally {
                        outs.values().forEach(GpuBuffer::close);
                    }
                }
            }
        }
        report.append(dmkFailures.isEmpty()
                ? "NORM-CHECK verdict dmk: PASS (fast exact bit-identical to the emulated contract; default within the contract bound and <= 1 ulp of the emulated tree; every trial)\n"
                : "NORM-CHECK verdict dmk: FAIL\n" + String.join("\n", dmkFailures) + "\n");
        report.append(handFailures.isEmpty()
                ? "NORM-CHECK verdict hand: IDENTICAL (every prototype bit-identical to Norms in both modes, every trial; the copy floor copies)\n"
                : "NORM-CHECK verdict hand: NOT IDENTICAL\n" + String.join("\n", handFailures) + "\n");
        report.append('\n').append(pipes);
        publish(report.toString(), "norm-check.txt");
        // the test fails only on Norms itself; the prototypes' verdict is read by check.sh
        assertTrue(dmkFailures.isEmpty(), String.join("; ", dmkFailures));
    }

    // --- speed (timing window) ---------------------------------------------------------------------------------------

    /** A call that alternates direction, a -> b then b -> a, so every call reads the previous call's output. */
    static Consumer<GpuCommandEncoder> pingPong(Call call, GpuBuffer a, GpuBuffer b) {
        boolean[] forward = {true};
        return e -> {
            if (forward[0]) call.encode(e, a, b);
            else call.encode(e, b, a);
            forward[0] = !forward[0];
        };
    }

    record Cell(double wallUs, double gpuUs, int encoders) {}

    /** Encoders of {@code perEncoder} calls, 4 of them (16 for one call each): wall microseconds per call, to size a cell. */
    double probe(Consumer<GpuCommandEncoder> call, int perEncoder) {
        int encoders = perEncoder == 1 ? 16 : 4;
        var recorded = new ArrayList<GpuCommandEncoder>();
        for (int i = 0; i < encoders; i++) {
            var e = device.encoder();
            for (int c = 0; c < perEncoder; c++) call.accept(e);
            recorded.add(e);
        }
        var subs = new ArrayList<GpuSubmission>();
        long t = System.nanoTime();
        for (var e : recorded) subs.add(device.queue().submit(e));
        for (var s : subs) assertTrue(s.await(WAIT));
        double us = (System.nanoTime() - t) / 1e3 / ((double) encoders * perEncoder);
        subs.forEach(GpuSubmission::close);
        recorded.forEach(GpuCommandEncoder::close);
        return us;
    }

    /**
     * Encoders of {@code perEncoder} calls back to back (at least 0.3 s), recorded first: wall and GPU microseconds per
     * call, each the median of 3.
     */
    Cell steady(Consumer<GpuCommandEncoder> call, int perEncoder, double estimateUs) {
        int encoders = (int) Math.max(4, Math.ceil(0.3e6 / (Math.max(0.25, estimateUs) * perEncoder)));
        double[] wall = new double[3], gpu = new double[3];
        for (int rep = 0; rep < 3; rep++) {
            var recorded = new ArrayList<GpuCommandEncoder>(encoders);
            for (int i = 0; i < encoders; i++) {
                var e = device.encoder();
                for (int c = 0; c < perEncoder; c++) call.accept(e);
                recorded.add(e);
            }
            var subs = new ArrayList<GpuSubmission>(encoders);
            long t = System.nanoTime();
            for (var e : recorded) subs.add(device.queue().submit(e));
            for (var s : subs) assertTrue(s.await(WAIT));
            double calls = (double) encoders * perEncoder;
            wall[rep] = (System.nanoTime() - t) / 1e3 / calls;
            double g = 0;
            boolean all = true;
            for (var s : subs) {
                var d = s.gpuTime();
                if (d.isPresent()) g += d.get().toNanos() / 1e3;
                else all = false;
            }
            gpu[rep] = all ? g / calls : Double.NaN;
            subs.forEach(GpuSubmission::close);
            recorded.forEach(GpuCommandEncoder::close);
        }
        Arrays.sort(wall);
        Arrays.sort(gpu);
        return new Cell(wall[1], gpu[1], encoders);
    }

    /** Profiled chains of {@code perEncoder} calls (each dispatch its own Metal encoder), 1 + 3 encoders, the first discarded. */
    double[] profiled(Consumer<GpuCommandEncoder> call, int perEncoder) {
        var times = new ArrayList<Double>();
        for (int rep = 0; rep < 4; rep++) {
            try (var e = device.encoder()) {
                e.profile();
                for (int c = 0; c < perEncoder; c++) call.accept(e);
                try (var s = device.queue().submit(e)) {
                    assertTrue(s.await(WAIT));
                    if (rep > 0) for (var d : s.dispatchTimes()) times.add(d.toNanos() / 1e3);
                }
            }
        }
        if (times.isEmpty()) return new double[] {Double.NaN, Double.NaN, Double.NaN, 0};
        times.sort(null);
        double mean = times.stream().mapToDouble(Double::doubleValue).average().orElse(Double.NaN);
        return new double[] {times.get(times.size() / 2), times.getFirst(), mean, times.size()};
    }

    static String num(double v) { return Double.isNaN(v) ? "null" : String.format(Locale.ROOT, "%.4f", v); }

    @Test void speed() {
        String tag = System.getProperty("phase3.normSpeed.tag", "run");
        boolean hands = Boolean.parseBoolean(System.getProperty("phase3.normSpeed.hands", "true"));
        int[] chains = Arrays.stream(System.getProperty("phase3.normSpeed.chains", "64,512").split(",")).map(String::trim)
                .filter(s -> !s.isEmpty()).mapToInt(Integer::parseInt).toArray();
        assertTrue(chains.length >= 1 && Arrays.stream(chains).allMatch(c -> c >= 2), "phase3.normSpeed.chains: lengths of at least 2");
        var json = new StringBuilder();
        var text = new StringBuilder("NORM-DMK " + tag + ": arm | mode | calls per encoder | wall us per call | GPU us per call | repeats | encoders\n");
        var rnd = new SplittableRandom(7);
        short[] x = new short[D];
        float[] w = new float[D];
        for (int i = 0; i < D; i++) { x[i] = f16(rnd.nextGaussian()); w[i] = (float) (0.5 + rnd.nextDouble()); }
        try (Norms fast = norms(device, false); Norms repro = norms(device, true);
             var ga = buffer(2L * D); var gb = buffer(2L * D); var gw = buffer(4L * D)) {
            try (var e = device.encoder()) {
                e.upload(ga, halfBytes(x));
                e.upload(gb, halfBytes(x));
                e.upload(gw, floatBytes(w));
                try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
            }
            var arms = new ArrayList<Arm>();
            arms.add(new Arm("dmk-default", "Norms RMS, FP16 in and out, default mode (device rsqrt), as MetalGraph encodes it", normsCall(fast, gw)));
            arms.add(new Arm("dmk-fast-exact", "Norms RMS, fast exact mode (fl(1/n) mean, fixedRsqrt)", normsCall(repro, gw)));
            for (var h : HANDS) {
                if (h.norm() && !hands) continue;
                arms.add(new Arm(h.name(), h.what(), handCall(pipeline(h, false), h.name(), gw)));
            }
            // every pipeline compiled and run once before any timing
            for (var arm : arms) {
                try (var e = device.encoder()) {
                    var c = pingPong(arm.call(), ga, gb);
                    for (int i = 0; i < 4; i++) c.accept(e);
                    try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
                }
            }
            json.append(String.format(Locale.ROOT, "{\"tag\":\"%s\",\"header\":true,\"d\":%d,\"m\":1,\"eps\":%s,\"arms\":[%s],\"chains\":%s,\"hands\":%s}%n",
                    tag, D, EPS, String.join(",", arms.stream().map(a -> "\"" + a.name() + "\"").toList()), Arrays.toString(chains), hands));
            var modes = new ArrayList<Integer>();
            modes.add(1);
            for (int c : chains) modes.add(c);
            var cells = new LinkedHashMap<String, Cell>();
            boolean first = true;
            for (int per : modes) {
                String mode = per == 1 ? "single" : "chain" + per;
                for (var arm : arms) {
                    int passes = first ? 2 : 1;   // the first timed cell is measured twice, the first discarded
                    for (int pass = 0; pass < passes; pass++) {
                        var call = pingPong(arm.call(), ga, gb);
                        double est = probe(call, per);
                        var runs = new ArrayList<Cell>();
                        do { runs.add(steady(call, per, est)); }
                        while (runs.size() < 8 && (runs.size() < 2
                                || Math.abs(runs.getLast().wallUs() / runs.get(runs.size() - 2).wallUs() - 1) > 0.01));
                        var c = runs.getLast();
                        boolean discarded = passes == 2 && pass == 0;
                        boolean settled = runs.size() < 8 || Math.abs(runs.getLast().wallUs() / runs.get(runs.size() - 2).wallUs() - 1) <= 0.01;
                        if (!discarded) cells.put(arm.name() + "|" + per, c);
                        text.append(String.format(Locale.ROOT, "%s%-15s | %-8s | %3d | %8.3f | %8.3f | %d%s | %d%n", discarded ? "(discarded) " : "",
                                arm.name(), mode, per, c.wallUs(), c.gpuUs(), runs.size(), settled ? "" : " (unstable)", c.encoders()));
                        StringBuilder ms = new StringBuilder("[");
                        for (int i = 0; i < runs.size(); i++) ms.append(i == 0 ? "" : ",").append(num(runs.get(i).wallUs()));
                        ms.append(']');
                        json.append(String.format(Locale.ROOT, "{\"tag\":\"%s\",\"arm\":\"%s\",\"mode\":\"%s\",\"per_encoder\":%d,\"wall_us\":%s,\"gpu_us\":%s,"
                                        + "\"repeats\":%d,\"settled\":%s,\"encoders\":%d,\"discarded\":%s,\"wall_measurements_us\":%s}%n",
                                tag, arm.name(), mode, per, num(c.wallUs()), num(c.gpuUs()), runs.size(), settled, c.encoders(), discarded, ms));
                    }
                    first = false;
                }
            }
            // marginal per-call cost between the shortest and the longest chain: the per-encoder cost removed
            if (chains.length >= 2) {
                int n1 = Arrays.stream(chains).min().getAsInt(), n2 = Arrays.stream(chains).max().getAsInt();
                if (n2 > n1) {
                    for (var arm : arms) {
                        var c1 = cells.get(arm.name() + "|" + n1);
                        var c2 = cells.get(arm.name() + "|" + n2);
                        double mw = (c2.wallUs() * n2 - c1.wallUs() * n1) / (n2 - n1);
                        double mg = (c2.gpuUs() * n2 - c1.gpuUs() * n1) / (n2 - n1);
                        text.append(String.format(Locale.ROOT, "%-15s | marginal | %d->%d | %8.3f | %8.3f | - | -%n", arm.name(), n1, n2, mw, mg));
                        json.append(String.format(Locale.ROOT, "{\"tag\":\"%s\",\"arm\":\"%s\",\"mode\":\"marginal\",\"from\":%d,\"to\":%d,\"wall_us\":%s,\"gpu_us\":%s}%n",
                                tag, arm.name(), n1, n2, num(mw), num(mg)));
                    }
                }
            }
            // profiled: the engine's profiled cycle measures each dispatch in its own Metal encoder
            for (var arm : arms) {
                double[] p = profiled(pingPong(arm.call(), ga, gb), 64);
                text.append(String.format(Locale.ROOT, "%-15s | profiled | 64 | median %.3f, min %.3f, mean %.3f us per dispatch (%d dispatches)%n",
                        arm.name(), p[0], p[1], p[2], (int) p[3]));
                json.append(String.format(Locale.ROOT, "{\"tag\":\"%s\",\"arm\":\"%s\",\"mode\":\"profiled\",\"per_encoder\":64,\"median_us\":%s,\"min_us\":%s,\"mean_us\":%s,\"n\":%d}%n",
                        tag, arm.name(), num(p[0]), num(p[1]), num(p[2]), (int) p[3]));
            }
            text.append("NORM-DMK arms:\n");
            for (var arm : arms) text.append("  ").append(arm.name()).append(": ").append(arm.what()).append('\n');
        }
        publish(text.toString(), "norm-dmk-" + tag + ".txt");
        publishQuiet(json.toString(), "norm-dmk-" + tag + ".jsonl");
    }

    // --- output ------------------------------------------------------------------------------------------------------

    void publish(String text, String file) {
        System.out.println(text);
        publishQuiet(text, file);
    }

    void publishQuiet(String text, String file) {
        String out = System.getProperty("phase3.normSpeed.out", "");
        if (out.isEmpty()) return;
        try {
            Files.createDirectories(Path.of(out));
            Files.writeString(Path.of(out, file), text);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The prototypes' tree pairs exactly as the shipped one: a CPU walk-through of both index schemes. */
    @Test void treePairing() {
        // shipped: level k adds p[c + k] into p[c] for c < k; record, for the final sum, the nested pairing as a string
        String[] shipped = new String[256];
        for (int c = 0; c < 256; c++) shipped[c] = "p" + c;
        for (int k = 128; k >= 1; k >>= 1) for (int c = 0; c < k; c++) shipped[c] = "(" + shipped[c] + "+" + shipped[c + k] + ")";
        // nsTreeSum256 for lane 0 (every lane ends with the same bits): cross levels from r_i = p[l + 32 i], then xor levels
        String[] lane = new String[32];
        for (int l = 0; l < 32; l++) {
            String[] r = new String[8];
            for (int i = 0; i < 8; i++) r[i] = "p" + (l + 32 * i);
            String a0 = "(" + r[0] + "+" + r[4] + ")", a1 = "(" + r[1] + "+" + r[5] + ")", a2 = "(" + r[2] + "+" + r[6] + ")", a3 = "(" + r[3] + "+" + r[7] + ")";
            lane[l] = "(" + "(" + a0 + "+" + a2 + ")" + "+" + "(" + a1 + "+" + a3 + ")" + ")";
        }
        for (int m = 16; m >= 1; m >>= 1) {
            String[] next = new String[32];
            for (int l = 0; l < 32; l++) next[l] = l < (l ^ m) ? "(" + lane[l] + "+" + lane[l ^ m] + ")" : "(" + lane[l ^ m] + "+" + lane[l] + ")";
            lane = next;
        }
        assertEquals(shipped[0], lane[0], "nsTreeSum256 pairs as DG_GROUP_REDUCE");
        for (int l = 1; l < 32; l++) assertEquals(lane[0], lane[l], "every lane holds the same sum (operands ordered)");
        // ns_simd32: lane q holds partials 8q + r
        String[][] acc = new String[32][8];
        for (int q = 0; q < 32; q++) for (int r = 0; r < 8; r++) acc[q][r] = "p" + (8 * q + r);
        for (int m = 16; m >= 1; m >>= 1) {
            String[][] next = new String[32][8];
            for (int q = 0; q < 32; q++) for (int r = 0; r < 8; r++)
                next[q][r] = q < (q ^ m) ? "(" + acc[q][r] + "+" + acc[q ^ m][r] + ")" : "(" + acc[q ^ m][r] + "+" + acc[q][r] + ")";
            acc = next;
        }
        for (int q = 0; q < 32; q++) {
            String[] a = acc[q];
            String d0 = "(" + a[0] + "+" + a[4] + ")", d1 = "(" + a[1] + "+" + a[5] + ")", d2 = "(" + a[2] + "+" + a[6] + ")", d3 = "(" + a[3] + "+" + a[7] + ")";
            String s = "(" + "(" + d0 + "+" + d2 + ")" + "+" + "(" + d1 + "+" + d3 + ")" + ")";
            assertEquals(shipped[0], s, "ns_simd32 lane " + q + " pairs as DG_GROUP_REDUCE");
        }
    }
}
