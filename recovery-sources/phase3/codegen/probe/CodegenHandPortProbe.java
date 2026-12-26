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
import org.dynamisengine.gpu.api.compute.KernelBundle;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix.Format;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * Phase 3 codegen probe (the maintainer, 2026-12-13 21:10), opt-in: how much of the o-projection GEMV gap (generic
 * SKINNY 31.1 us against llama.cpp's 24.4 us, 4096 x 4096 Q4_K, m = 1) is Slang's code generation. The subject is a
 * hand-written MSL port of SKINNY's o-shape pipeline ({@code codegen/gemm_q4k_o_hand.metal}, test resources) with the
 * same arithmetic, summation order, thread mapping, group shape and barriers; only the code differs (16-byte loads,
 * straight-line units, {@code device const}, no generic-format machinery). It is loaded through DynamisGPU's own
 * pipeline path ({@code device.pipeline} with an MSL-source {@link KernelBundle}), so it gets the same compile options
 * as the shipped kernels (math mode safe, precise functions, {@code #pragma METAL fp contract(off)} prepended).
 * <ul>
 *   <li>{@link #equality}: SKINNY ({@link QuantizedGemm#createForFixedDispatches}) against every hand variant, FP16
 *       output (as timed) and FP32 output (the strong check: no FP16 rounding hides a low-bit difference), four
 *       trials (quantized and raw random weights, ordinary and wide-range activations with signed zeros and
 *       subnormals). The safe variants must be bit-identical; fast-math variants are only reported.
 *   <li>{@link #ab}: cold weights (at least 256 MiB of copies cycled), unprofiled, one GEMV in flight, timed with
 *       {@link CacheBoundaryProbe}'s {@code probe} and {@code steady} and its 1% stability rule (at most 8 repeats);
 *       the first timed cell is measured twice and its first result discarded. Order: Slang SKINNY, hand with
 *       pragmas, hand without pragmas, the extra arms, Slang SKINNY again. Each arm's output is first compared with
 *       SKINNY's (one call), and the report says whether it is bit-identical.
 * </ul>
 * Properties: {@code phase3.codegen=true} (required), {@code phase3.codegen.extraArms} (comma list of {@code fixed}
 * and {@code fast}; default none), {@code phase3.codegen.metallib} (a metallib of the kernel built outside DynamisGPU,
 * for example with fast math: adds the arm {@code hand-metallib}), {@code phase3.codegen.rounds} (A/B repeats of the
 * whole order, default 1), {@code phase3.codegen.llamaUs} (default 24.4), {@code phase3.codegen.out} (a directory for
 * the report files). Run the build gap's equality with {@code -Dtest=CodegenHandPortProbe#equality} and the timing
 * window's A/B with {@code -Dtest=CodegenHandPortProbe#ab}, both with {@code -Dcompute.metal.required=true}.
 */
@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
@EnabledIfSystemProperty(named = "phase3.codegen", matches = "true")
class CodegenHandPortProbe {
    static final Duration WAIT = Duration.ofSeconds(120);
    static final int N = 4096, K = 4096;
    static final QuantizedMatrix W = new QuantizedMatrix(Format.Q4K, 256, N, K);
    static final GemmF16.Shape SHAPE = GemmF16.Shape.ofTransposedB(1, N, K, 1, 0);
    /** SKINNY's grid at this shape with the paired mapping: 16 columns per 256-thread group. */
    static final Dimensions GROUPS = new Dimensions(N / 16, 1, 1);
    static final String ENTRY = "gemm_q4k_o_hand";
    static final String PRAGMAS = "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n";
    static final String FAST = "#pragma METAL fp math_mode(fast)\n#pragma METAL fp contract(fast)\n";
    static final int PARAM_BYTES = 16;
    GpuDevice device;

    @BeforeEach void open() { device = new org.dynamisengine.gpu.metal.MetalProvider().adapters().getFirst().open(); }
    @AfterEach void close() { device.close(); }

    GpuBuffer buffer(long bytes) {
        return device.allocate(new BufferDescriptor(Math.max(4, (bytes + 3) & ~3L),
                EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }

    // --- the hand variants ---------------------------------------------------------------------------------------

    /**
     * A hand variant: MSL text (DynamisGPU compiles it with the shipped kernels' options), or a metallib. Safe variants
     * must be bit-identical to SKINNY; {@code safe == false} marks fast math, whose bits are only reported.
     */
    record Variant(String name, String what, String source, byte[] metallib, boolean safe) {}

    static String resource(String name) {
        try (InputStream in = CodegenHandPortProbe.class.getResourceAsStream("codegen/" + name)) {
            if (in == null) throw new IllegalStateException("test resource missing: codegen/" + name + " (run phase3/codegen/install.sh)");
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static List<String> extraArms() {
        var list = new ArrayList<String>();
        for (String s : System.getProperty("phase3.codegen.extraArms", "").split(",")) {
            String t = s.trim();
            if (t.isEmpty()) continue;
            if (!t.equals("fixed") && !t.equals("fast")) throw new IllegalArgumentException("phase3.codegen.extraArms: fixed or fast, not " + t);
            list.add(t);
        }
        return list;
    }

    /** The hand variants in A/B order: with pragmas, without, then the extra arms asked for. */
    static List<Variant> variants(List<String> extras) {
        String withPragmas = resource("gemm_q4k_o_hand.metal"), without = resource("gemm_q4k_o_hand_nopragmas.metal");
        // the two files must differ by the two pragma lines only
        assertTrue(withPragmas.contains(PRAGMAS), "gemm_q4k_o_hand.metal carries both pragmas, adjacent");
        assertEquals(withPragmas.replace(PRAGMAS, ""), without, "the no-pragma file is the pragma file without its two pragma lines");
        var list = new ArrayList<Variant>();
        list.add(new Variant("hand-pragmas", "hand MSL, safe math + contract(off) pragmas", withPragmas, null, true));
        list.add(new Variant("hand-nopragmas", "hand MSL, no pragmas (DynamisGPU's options still force safe, contract off)", without, null, true));
        for (String extra : extras) {
            if (extra.equals("fixed"))
                list.add(new Variant("hand-fixed", "hand MSL with pragmas, K = N = 4096 compiled in, step loop unrolled", "#define HAND_FIXED_SHAPE 1\n" + withPragmas, null, true));
            else
                list.add(new Variant("hand-fast", "hand MSL, math_mode(fast) + contract(fast) pragmas over DynamisGPU's options", FAST + without, null, false));
        }
        String lib = System.getProperty("phase3.codegen.metallib", "");
        if (!lib.isEmpty()) {
            try {
                list.add(new Variant("hand-metallib", "hand MSL compiled outside DynamisGPU: " + lib, null, Files.readAllBytes(Path.of(lib)), false));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }
        return list;
    }

    /** The variant's pipeline for FP16 (or, with {@code f32}, FP32) output; null for a metallib's FP32 (not derivable). */
    GpuComputePipeline pipeline(Variant v, boolean f32) {
        KernelBundle.Executable ex;
        if (v.metallib() != null) {
            if (f32) return null;
            ex = new KernelBundle.Executable(KernelBundle.Format.METALLIB, v.metallib());
        } else {
            String text = f32 ? "#define HAND_OUT_F32 1\n" + v.source() : v.source();
            ex = new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE, text.getBytes(StandardCharsets.UTF_8));
        }
        var executables = new EnumMap<Backend, KernelBundle.Executable>(Backend.class);
        executables.put(Backend.METAL, ex);
        var bundle = new KernelBundle("phase3.codegen." + v.name() + (f32 ? ".f32" : ""), "test", executables);
        var layout = new BindingLayout(List.of(new BindingLayout.BufferBinding(0, Access.READ, 2L * K),
                new BindingLayout.BufferBinding(1, Access.READ, W.bytes()),
                new BindingLayout.BufferBinding(2, Access.WRITE, (f32 ? 4L : 2L) * N)), PARAM_BYTES);
        return device.pipeline(new PipelineDescriptor(bundle, ENTRY, layout, new Dimensions(256, 1, 1), Map.of(),
                Set.of(GpuCapabilities.FP32, GpuCapabilities.FP16), Set.of(GpuCapabilities.SUBGROUP_SHUFFLE)));
    }

    /** HandParams: n, k, the parameter word offset, alpha (SHAPE's 1). */
    static byte[] params() {
        return ByteBuffer.allocate(PARAM_BYTES).order(ByteOrder.LITTLE_ENDIAN).putInt(N).putInt(K)
                .putInt(Math.toIntExact(W.parameterOffset() / 4)).putFloat(SHAPE.alpha()).array();
    }

    static void dispatch(GpuCommandEncoder e, GpuComputePipeline p, String name, GpuBuffer a, GpuBuffer w, GpuBuffer c) {
        e.dispatch(p, Map.of(0, a, 1, w, 2, c), params(), GROUPS, "phase3.codegen." + name);
    }

    /** The route SKINNY must take here, so the hand kernel ports the pipeline that actually runs. */
    static void checkRoute(QuantizedGemm g) {
        assertEquals(QuantizedGemm.Algorithm.SKINNY, g.algorithm(SHAPE, W), "the o shape runs SKINNY");
        assertEquals(32, g.threads(), "the paired mapping (32 threads per output)");
        assertEquals("", QuantizedGemm.skinnyTree(g.threads(), QuantizedGemm.rowsTier(1)), "SKINNY's group-memory tree at one row");
        assertEquals(1, QuantizedGemm.rowsTier(1), "QROWS 1");
        assertEquals(16, QuantizedGemm.skinnyColumns(g.threads(), ""), "16 columns per group");
        assertEquals(0, W.parameterOffset() % 16, "the parameter records on 16 bytes");
    }

    // --- operands --------------------------------------------------------------------------------------------------

    /** Activations: 0 Gaussian; 1 wide range (FP16 subnormals to ~2^7), with +0, -0, the smallest subnormals and 255.9. */
    static short[] activations(int style, long seed) {
        var r = new SplittableRandom(seed);
        short[] a = new short[K];
        for (int i = 0; i < K; i++) {
            float v = (float) r.nextGaussian();
            if (style == 1) v = Math.scalb(v, r.nextInt(-22, 5));
            a[i] = Float.floatToFloat16(v);
        }
        if (style == 1) { a[0] = 0; a[1] = (short) 0x8000; a[2] = 1; a[3] = (short) 0x8001; a[4] = (short) 0x5BFF; }
        return a;
    }

    /** Quantized weights: Gaussian (0.02), with style 1 spreading row magnitudes over 2^-7 .. 2^7. */
    static byte[] quantizedWeights(int style, long seed) {
        if (style == 0) return CacheBoundaryProbe.weights(W, seed);
        var r = new SplittableRandom(seed);
        float[] values = new float[N * K];
        for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02 * Math.scalb(1.0, (i / K) % 15 - 7));
        return W.quantize(values);
    }

    /**
     * Raw random packed bytes: every code and every scale byte random (so every 6-bit scale pattern, both halves of
     * get_scale_min_k4), d and dmin random finite halves of either sign, from zero and subnormals to 2^-6.
     */
    static byte[] rawWeights(long seed) {
        var r = new SplittableRandom(seed);
        byte[] out = new byte[Math.toIntExact(W.bytes())];
        int params = Math.toIntExact(W.parameterOffset());
        for (int i = 0; i < params; i++) out[i] = (byte) r.nextInt(256);
        var bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN);
        for (int at = params; at + 16 <= out.length; at += 16) {
            bb.putShort(at, randomHalf(r));
            bb.putShort(at + 2, randomHalf(r));
            for (int t = 4; t < 16; t++) out[at + t] = (byte) r.nextInt(256);
        }
        return out;
    }

    static short randomHalf(SplittableRandom r) {
        int exponent = r.nextInt(0, 10), mantissa = r.nextInt(1024), sign = r.nextBoolean() ? 0x8000 : 0;
        return (short) (sign | exponent << 10 | mantissa);
    }

    record Trial(String name, byte[] weights, short[] a) {}

    static List<Trial> trials() {
        return List.of(new Trial("quantized Gaussian W, Gaussian A", quantizedWeights(0, 7), activations(0, 99)),
                new Trial("quantized W rows 2^-7..2^7, wide A", quantizedWeights(1, 11), activations(1, 101)),
                new Trial("raw random W, Gaussian A", rawWeights(13), activations(0, 103)),
                new Trial("raw random W, wide A", rawWeights(17), activations(1, 107)));
    }

    /** Differing elements of two outputs (2 or 4 bytes each) and the first one, as bits and values. */
    record Diff(int count, String first) {}

    static Diff diff(byte[] expected, byte[] actual, int width) {
        var x = ByteBuffer.wrap(expected).order(ByteOrder.LITTLE_ENDIAN);
        var y = ByteBuffer.wrap(actual).order(ByteOrder.LITTLE_ENDIAN);
        int count = 0;
        String first = "-";
        for (int i = 0; i < expected.length / width; i++) {
            long u = width == 2 ? x.getShort(2 * i) & 0xFFFF : x.getInt(4 * i) & 0xFFFFFFFFL;
            long v = width == 2 ? y.getShort(2 * i) & 0xFFFF : y.getInt(4 * i) & 0xFFFFFFFFL;
            if (u == v) continue;
            if (count++ == 0) {
                float fu = width == 2 ? Float.float16ToFloat((short) u) : Float.intBitsToFloat((int) u);
                float fv = width == 2 ? Float.float16ToFloat((short) v) : Float.intBitsToFloat((int) v);
                first = String.format(Locale.ROOT, "column %d: SKINNY %s (%s), hand %s (%s)", i, Long.toHexString(u), fu, Long.toHexString(v), fv);
            }
        }
        return new Diff(count, first);
    }

    void publish(StringBuilder report, String file) {
        String text = report.toString();
        System.out.println(text);
        String out = System.getProperty("phase3.codegen.out", "");
        if (out.isEmpty()) return;
        try {
            Files.createDirectories(Path.of(out));
            Files.writeString(Path.of(out, file), text);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static String limits(GpuComputePipeline p) {
        var l = p.limits();
        return l.maxThreads() + " threads, width " + l.executionWidth() + ", group memory " + l.groupSharedBytes();
    }

    // --- equality (build gap) --------------------------------------------------------------------------------------

    @Test void equality() {
        var variants = variants(extraArms());
        var report = new StringBuilder("CODEGEN-EQUALITY arm | output | trial | differing / " + N + " | first difference\n");
        var pipes = new StringBuilder("CODEGEN-EQUALITY pipelines (max threads per group: register use)\n");
        var failures = new ArrayList<String>();
        try (var g16 = QuantizedGemm.createForFixedDispatches(device, GemmF16.Input.FP16, Precision.FP16);
             var g32 = QuantizedGemm.createForFixedDispatches(device, GemmF16.Input.FP16, Precision.FP32)) {
            checkRoute(g16);
            checkRoute(g32);
            pipes.append("slang-skinny FP16 | ").append(limits(g16.skinnyPipeline(W, 1))).append('\n');
            pipes.append("slang-skinny FP32 | ").append(limits(g32.skinnyPipeline(W, 1))).append('\n');
            var p16 = new LinkedHashMap<Variant, GpuComputePipeline>();
            var p32 = new LinkedHashMap<Variant, GpuComputePipeline>();
            for (var v : variants) {
                try {
                    p16.put(v, pipeline(v, false));
                    var f32 = pipeline(v, true);
                    if (f32 != null) p32.put(v, f32);
                    pipes.append(v.name()).append(" FP16 | ").append(limits(p16.get(v))).append('\n');
                } catch (RuntimeException ex) {
                    pipes.append(v.name()).append(" | COMPILE FAILED: ").append(ex.getMessage()).append('\n');
                    if (v.safe()) failures.add(v.name() + " does not compile: " + ex.getMessage());
                }
            }
            for (var trial : trials()) {
                try (var ga = buffer(2L * K); var gw = buffer(W.bytes()); var ref16 = buffer(2L * N); var ref32 = buffer(4L * N)) {
                    var outs16 = new LinkedHashMap<Variant, GpuBuffer>();
                    var outs32 = new LinkedHashMap<Variant, GpuBuffer>();
                    try {
                        for (var v : p16.keySet()) outs16.put(v, buffer(2L * N));
                        for (var v : p32.keySet()) outs32.put(v, buffer(4L * N));
                        GpuReadback r16 = null, r32 = null;
                        var h16 = new LinkedHashMap<Variant, GpuReadback>();
                        var h32 = new LinkedHashMap<Variant, GpuReadback>();
                        try (var e = device.encoder()) {
                            e.upload(ga, QuantizedConformance.halfBytes(trial.a()));
                            e.upload(gw, trial.weights());
                            // distinct NaN fills: an output a kernel did not write can't match SKINNY's
                            e.fill(ref16, 0x7E007E00);
                            e.fill(ref32, 0x7FC00000);
                            for (var o : outs16.values()) e.fill(o, 0x7C017C01);
                            for (var o : outs32.values()) e.fill(o, 0x7F800001);
                            g16.encode(e, ga, W, gw, ref16, SHAPE);
                            g32.encode(e, ga, W, gw, ref32, SHAPE);
                            for (var en : p16.entrySet()) dispatch(e, en.getValue(), en.getKey().name(), ga, gw, outs16.get(en.getKey()));
                            for (var en : p32.entrySet()) dispatch(e, en.getValue(), en.getKey().name() + ".f32", ga, gw, outs32.get(en.getKey()));
                            r16 = e.download(ref16);
                            r32 = e.download(ref32);
                            for (var en : outs16.entrySet()) h16.put(en.getKey(), e.download(en.getValue()));
                            for (var en : outs32.entrySet()) h32.put(en.getKey(), e.download(en.getValue()));
                            try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
                        }
                        byte[] e16 = r16.bytes(), e32 = r32.bytes();
                        // SKINNY wrote every output (FP32: no NaN at all from these operands)
                        var f32 = ByteBuffer.wrap(e32).order(ByteOrder.LITTLE_ENDIAN);
                        int nan = 0, inf16 = 0;
                        for (int i = 0; i < N; i++) if (Float.isNaN(f32.getFloat(4 * i))) nan++;
                        var f16 = ByteBuffer.wrap(e16).order(ByteOrder.LITTLE_ENDIAN);
                        for (int i = 0; i < N; i++) if (Float.isInfinite(Float.float16ToFloat(f16.getShort(2 * i)))) inf16++;
                        if (nan != 0) failures.add("SKINNY's FP32 output has " + nan + " NaN in trial " + trial.name() + " (unwritten outputs or bad operands)");
                        report.append(String.format(Locale.ROOT, "slang-skinny | FP16 | %s | (reference; %d of %d outputs overflow FP16) | -%n", trial.name(), inf16, N));
                        for (var v : p16.keySet()) {
                            var d16 = diff(e16, h16.get(v).bytes(), 2);
                            report.append(String.format(Locale.ROOT, "%s | FP16 | %s | %d | %s%n", v.name(), trial.name(), d16.count(), d16.first()));
                            if (v.safe() && d16.count() != 0) failures.add(v.name() + " FP16, " + trial.name() + ": " + d16.count() + " differ; " + d16.first());
                            if (h32.containsKey(v)) {
                                var d32 = diff(e32, h32.get(v).bytes(), 4);
                                report.append(String.format(Locale.ROOT, "%s | FP32 | %s | %d | %s%n", v.name(), trial.name(), d32.count(), d32.first()));
                                if (v.safe() && d32.count() != 0) failures.add(v.name() + " FP32, " + trial.name() + ": " + d32.count() + " differ; " + d32.first());
                            }
                        }
                    } finally {
                        outs16.values().forEach(GpuBuffer::close);
                        outs32.values().forEach(GpuBuffer::close);
                    }
                }
            }
        }
        report.append(failures.isEmpty() ? "CODEGEN-EQUALITY verdict: every safe variant is bit-identical to SKINNY (FP16 and FP32 outputs, every trial)\n"
                : "CODEGEN-EQUALITY verdict: NOT IDENTICAL\n" + String.join("\n", failures) + "\n");
        report.append('\n').append(pipes).append('\n');
        publish(report, "codegen-equality.txt");
        assertTrue(failures.isEmpty(), String.join("; ", failures));
    }

    // --- A/B (timing window) ---------------------------------------------------------------------------------------

    /** One arm of the A/B: SKINNY ({@code pipeline == null}) or a hand variant. */
    record Arm(String name, String what, GpuComputePipeline pipeline, boolean safe) {}

    @Test void ab() {
        int rounds = Integer.getInteger("phase3.codegen.rounds", 1);
        double llamaUs = Double.parseDouble(System.getProperty("phase3.codegen.llamaUs", "24.4"));
        int copies = (int) Math.max(1, Math.ceilDiv(256L << 20, W.bytes()));
        byte[] packed = CacheBoundaryProbe.tiled(W, 7);
        var r = new SplittableRandom(99);
        short[] a = new short[K];
        for (int i = 0; i < a.length; i++) a[i] = Float.floatToFloat16((float) r.nextGaussian());
        var timing = new CacheBoundaryProbe();
        timing.device = device;
        var report = new StringBuilder(String.format(Locale.ROOT,
                "CODEGEN o projection 4096 x 4096 Q4_K, m = 1, FP16 in and out, no epilogue; %d copies (%.0f MiB) cycled, unprofiled, one GEMV in flight%n",
                copies, copies * W.bytes() / 1048576.0));
        report.append("arm | us per call | GB/s | repeats | bit-identical to SKINNY | max threads per group | what\n");
        var notes = new StringBuilder();
        var results = new LinkedHashMap<String, List<Double>>();
        var identical = new LinkedHashMap<String, String>();
        try (var g = QuantizedGemm.createForFixedDispatches(device, GemmF16.Input.FP16, Precision.FP16)) {
            checkRoute(g);
            // every pipeline is compiled before any timing
            var arms = new ArrayList<Arm>();
            var skinny = new Arm("slang-skinny", "generic SKINNY (Slang), the engine's route", null, true);
            arms.add(skinny);
            for (var v : variants(extraArms())) {
                try {
                    arms.add(new Arm(v.name(), v.what(), pipeline(v, false), v.safe()));
                } catch (RuntimeException ex) {
                    notes.append("arm ").append(v.name()).append(" dropped: it does not compile: ").append(ex.getMessage()).append('\n');
                }
            }
            arms.add(new Arm("slang-skinny-again", "generic SKINNY again (drift bracket)", null, true));
            var maxThreads = new LinkedHashMap<String, Integer>();
            for (var arm : arms) maxThreads.put(arm.name(), (arm.pipeline() == null ? g.skinnyPipeline(W, 1) : arm.pipeline()).limits().maxThreads());
            var weightCopies = new ArrayList<GpuBuffer>();
            try (var ga = buffer(2L * K); var gc = buffer(2L * N)) {
                for (int c = 0; c < copies; c++) weightCopies.add(buffer(packed.length));
                for (var w : weightCopies) {
                    try (var e = device.encoder()) {
                        e.upload(ga, QuantizedConformance.halfBytes(a));
                        e.upload(w, packed);
                        try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
                    }
                }
                // one call of each arm on copy 0 against SKINNY's: the report never calls a differing arm identical
                var checks = new ArrayList<GpuBuffer>();
                try {
                    var reads = new ArrayList<GpuReadback>();
                    try (var e = device.encoder()) {
                        for (var arm : arms) {
                            var out = buffer(2L * N);
                            checks.add(out);
                            e.fill(out, 0x7C017C01);
                            if (arm.pipeline() == null) g.encode(e, ga, W, weightCopies.getFirst(), out, SHAPE);
                            else dispatch(e, arm.pipeline(), arm.name(), ga, weightCopies.getFirst(), out);
                            reads.add(e.download(out));
                        }
                        try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
                    }
                    byte[] reference = reads.getFirst().bytes();
                    for (int i = 0; i < arms.size(); i++) {
                        var d = diff(reference, reads.get(i).bytes(), 2);
                        identical.put(arms.get(i).name(), i == 0 ? "(reference)" : d.count() == 0 ? "yes" : "NO: " + d.count() + " of " + N + " differ");
                    }
                } finally {
                    checks.forEach(GpuBuffer::close);
                }
                boolean first = true;
                for (int round = 0; round < rounds; round++) {
                    for (var arm : arms) {
                        int passes = first ? 2 : 1;   // the first timed cell of the process is measured twice, the first discarded
                        for (int pass = 0; pass < passes; pass++) {
                            int[] next = {0};
                            Consumer<GpuCommandEncoder> call = e -> {
                                var w = weightCopies.get(next[0]);
                                if (arm.pipeline() == null) g.encode(e, ga, W, w, gc, SHAPE);
                                else dispatch(e, arm.pipeline(), arm.name(), ga, w, gc);
                                next[0] = (next[0] + 1) % copies;
                            };
                            double est = timing.probe(call);
                            List<Double> runs = new ArrayList<>();
                            do { runs.add(timing.steady(call, est, copies)); }
                            while (runs.size() < 8 && (runs.size() < 2 || Math.abs(runs.get(runs.size() - 1) / runs.get(runs.size() - 2) - 1) > 0.01));
                            double us = runs.getLast(), gbs = W.bytes() / us / 1e3;
                            boolean discarded = passes == 2 && pass == 0;
                            if (!discarded) results.computeIfAbsent(arm.name(), k -> new ArrayList<>()).add(us);
                            report.append(String.format(Locale.ROOT, "%s%s%s | %8.2f | %6.1f | %d%s | %s | %d | %s%n", discarded ? "(discarded) " : "",
                                    arm.name(), rounds > 1 ? " (round " + (round + 1) + ")" : "", us, gbs, runs.size(), runs.size() == 8 ? " (unstable)" : "",
                                    identical.get(arm.name()), maxThreads.get(arm.name()), arm.what()));
                        }
                        first = false;
                    }
                }
            } finally {
                weightCopies.forEach(GpuBuffer::close);
            }
        }
        // the summary: each arm against the mean of the two SKINNY brackets, and the share of the gap to llama.cpp
        double s1 = mean(results.get("slang-skinny")), s2 = mean(results.get("slang-skinny-again")), skinnyUs = (s1 + s2) / 2;
        report.append(String.format(Locale.ROOT, "%nCODEGEN summary: SKINNY %.2f us (brackets %.2f and %.2f, drift %+.1f%%); llama.cpp %.2f us; gap %.2f us%n",
                skinnyUs, s1, s2, 100 * (s2 / s1 - 1), llamaUs, skinnyUs - llamaUs));
        report.append("arm | us | vs SKINNY us | vs SKINNY % | share of the gap to llama.cpp closed | bit-identical\n");
        for (var en : results.entrySet()) {
            if (en.getKey().startsWith("slang-skinny")) continue;
            double us = mean(en.getValue());
            report.append(String.format(Locale.ROOT, "%s | %.2f | %+.2f | %+.1f%% | %.0f%% | %s%n", en.getKey(), us, us - skinnyUs,
                    100 * (us / skinnyUs - 1), 100 * (skinnyUs - us) / (skinnyUs - llamaUs), identical.get(en.getKey())));
        }
        if (!notes.isEmpty()) report.append(notes);
        report.append('\n');
        publish(report, "codegen-report.txt");
    }

    static double mean(List<Double> values) { return values.stream().mapToDouble(Double::doubleValue).average().orElse(Double.NaN); }
}
