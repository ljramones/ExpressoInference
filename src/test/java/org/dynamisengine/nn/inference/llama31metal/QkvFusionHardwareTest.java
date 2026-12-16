package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3 prototype gate (Larry, 2026-12-12 19:10): the fused q|k|v GEMV (one 6,144-row SKINNY dispatch per single-row
 * decode step, {@code -Dexpresso.fusedQkv=true}) gives the unfused path's logits bit for bit, in both numeric modes:
 * the same prefill, then decode steps with logits read back. (The 4K and 32K captures are checked by
 * phase3/fused-qkv-gate.sh.) Prototype only: no timing.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class QkvFusionHardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static List<float[]> decode(Path file, LlamaModel.NumericMode mode, boolean fused, int[] layers) throws Exception {
        System.setProperty(MetalGraph.FUSED_QKV_PROPERTY, Boolean.toString(fused));   // explicit both ways: the default is on
        try (var model = LlamaModel.open(file, 4096, mode); var s = model.session()) {
            Field g = LlamaModel.class.getDeclaredField("graph");
            g.setAccessible(true);
            layers[0] = ((MetalGraph) g.get(model)).fusedQkvLayers();
            var out = new ArrayList<float[]>();
            s.append(prompt(300, 21));
            int[] steps = prompt(33, 22);
            for (int i = 1; i < steps.length; i++) out.add(s.append(new int[] {steps[i]}, 0)[0]);
            return out;
        } finally {
            System.clearProperty(MetalGraph.FUSED_QKV_PROPERTY);
        }
    }

    private static List<float[]> decodeSingle(Path file, LlamaModel.NumericMode mode) throws Exception {
        return decodeSingle(file, mode, MetalGraph.QKV_SINGLE_PROPERTY, "true", "qgemm.qkv.", 32);
    }

    private static List<float[]> decodeSingle(Path file, LlamaModel.NumericMode mode, String property, String label) throws Exception {
        return decodeSingle(file, mode, property, "true", label, 32);
    }

    private static List<float[]> decodeSingle(Path file, LlamaModel.NumericMode mode, String property, String value, String label,
                                              int layers) throws Exception {
        System.setProperty(property, value);
        try (var model = LlamaModel.open(file, 4096, mode); var s = model.session()) {
            model.profileDispatches(true);
            var out = new ArrayList<float[]>();
            s.append(prompt(300, 21));
            int[] steps = prompt(33, 22);
            for (int i = 1; i < steps.length; i++) {
                out.add(s.append(new int[] {steps[i]}, 0)[0]);
                long single = model.lastStep().dispatches().stream().filter(d -> d.label().startsWith(label)).count();
                assertEquals(layers, single, layers + " layers' q|k|v in one single-row dispatch");
            }
            return out;
        } finally {
            System.clearProperty(property);
        }
    }

    /** Phase 3 (design note 3a): the attention norm folded into the single-row q|k|v kernel, against the unfused path. */
    @Test void normPrologueDecodeIsBitIdenticalToUnfused() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var plain = decode(file, mode, false, new int[1]);
            var folded = decodeSingle(file, mode, MetalGraph.QKV_NORM_PROPERTY, "qgemm.qkvnorm.");
            for (int i = 0; i < plain.size(); i++) assertArrayEquals(plain.get(i), folded.get(i), mode + ": decode step " + i);
            System.out.printf("qkv + norm prologue %s: 32 of 32 layers; %d decode steps bit-identical to unfused%n", mode, plain.size());
        }
    }

    /** Phase 3 (2026-12-13): the single-row q|k|v kernel, every layer (v Q4_K or Q6_K), against the unfused path. */
    @Test void singleRowQkvDecodeIsBitIdenticalToUnfused() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var plain = decode(file, mode, false, new int[1]);
            var single = decodeSingle(file, mode);
            for (int i = 0; i < plain.size(); i++) assertArrayEquals(plain.get(i), single.get(i), mode + ": decode step " + i);
            System.out.printf("single-row qkv %s: 32 of 32 layers in one dispatch; %d decode steps bit-identical to unfused%n", mode, plain.size());
        }
    }

    /** The coverage split (2026-12-13): the single-row kernel on the 16 layers whose v is Q4_K only. */
    @Test void singleRowQkvOnQ4vLayersIsBitIdenticalToUnfused() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var plain = decode(file, mode, false, new int[1]);
            var single = decodeSingle(file, mode, MetalGraph.QKV_SINGLE_PROPERTY, "q4v", "qgemm.qkv.q4v", 16);
            for (int i = 0; i < plain.size(); i++) assertArrayEquals(plain.get(i), single.get(i), mode + ": decode step " + i);
            System.out.printf("single-row qkv (q4v layers) %s: 16 of 32 layers in one dispatch; %d decode steps bit-identical to unfused%n",
                    mode, plain.size());
        }
    }

    /** The combination (2026-12-13 19:50): the fused prototype on the 16 Q4_K-v layers, the single-row kernel on the 16 Q6_K-v. */
    @Test void fusedPlusSingleRowOnQ6vLayersIsBitIdenticalToUnfused() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var plain = decode(file, mode, false, new int[1]);
            System.setProperty(MetalGraph.FUSED_QKV_PROPERTY, "true");
            List<float[]> combined;
            try {
                combined = decodeSingle(file, mode, MetalGraph.QKV_SINGLE_PROPERTY, "q6v", "qgemm.qkv.q6v", 16);
            } finally {
                System.clearProperty(MetalGraph.FUSED_QKV_PROPERTY);
            }
            for (int i = 0; i < plain.size(); i++) assertArrayEquals(plain.get(i), combined.get(i), mode + ": decode step " + i);
            System.out.printf("fused (q4v layers) + single-row (q6v layers) %s: 16 + 16 layers; %d decode steps bit-identical to unfused%n",
                    mode, plain.size());
        }
    }

    @Test void fusedQkvDecodeIsBitIdenticalToUnfused() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            int[] fusedLayers = new int[1], none = new int[1];
            var plain = decode(file, mode, false, none);
            var fused = decode(file, mode, true, fusedLayers);
            assertEquals(0, none[0]);
            assertTrue(fusedLayers[0] > 0, "some layers fuse");
            for (int i = 0; i < plain.size(); i++) assertArrayEquals(plain.get(i), fused.get(i), mode + ": decode step " + i);
            System.out.printf("fused qkv %s: %d of 32 layers fused (the rest have a Q6_K v); %d decode steps bit-identical to unfused%n",
                    mode, fusedLayers[0], plain.size());
        }
    }
}
