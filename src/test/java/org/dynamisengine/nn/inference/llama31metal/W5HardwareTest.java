package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.SplittableRandom;
import org.dynamisengine.nn.gpu.primitives.Sampler;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/** Phase 2a W5 on the qualified checkpoint: device sampling and the append forms. */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class W5HardwareTest {
    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    /**
     * generate() draws on the device: greedy tokens equal the host argmax of the returned logits (greedy outputs don't
     * change), and sampled tokens equal the C2.7 CPU twin applied to the returned logits at each token's absolute
     * position.
     */
    @Test void generationDrawsOnTheDeviceLikeTheTwin() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] ids = prompt(700, 5);   // more than one 512-row prompt pass
        int steps = 24;
        try (var model = LlamaModel.open(file, 2048)) {
            for (double temperature : new double[] {0.0, 0.8}) {
                long seed = 20261211L;
                int[] generated;
                try (var s = model.session()) { generated = s.generate(ids, steps, temperature, seed); }
                assertTrue(generated.length > 0);
                var settings = temperature == 0 ? Sampler.Settings.greedy() : new Sampler.Settings((float) temperature, 0, 1f, seed);
                try (var s = model.session()) {
                    float[] logits = s.prefill(ids);
                    for (int i = 0; i < generated.length; i++) {
                        int position = ids.length + i;
                        int expect = temperature == 0 ? argmax(logits)
                                : Sampler.reference(logits, 0, logits.length, new Sampler.Draw(settings, position));
                        assertEquals(expect, generated[i], "T " + temperature + " token " + i);
                        logits = s.decode(generated[i]);
                    }
                }
                try (var s = model.session()) {
                    assertArrayEquals(generated, s.generate(ids, steps, temperature, seed), "the same prompt and seed repeat");
                }
            }
        }
    }

    /**
     * Append equals decode: an append of 1-16 tokens (either form), and of more in the decode form, gives every token
     * the logits, and the following decode the bits, that decoding them one at a time gives.
     */
    @Test void appendsEqualDecodingTokenByToken() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefix = prompt(300, 7);
        try (var model = LlamaModel.open(file, 1024); var base = model.session()) {
            base.append(prefix);
            for (int n : new int[] {1, 2, 3, 4, 8, 15, 16, 17, 40}) {
                int[] tokens = prompt(n + 1, 100 + n);
                int[] rows = new int[n];
                for (int i = 0; i < n; i++) rows[i] = i;
                var forms = n <= 16 ? new LlamaModel.AppendForm[] {LlamaModel.AppendForm.PREFILL, LlamaModel.AppendForm.DECODE}
                        : new LlamaModel.AppendForm[] {LlamaModel.AppendForm.DECODE};
                float[][] decoded = new float[n][];
                float[] after;
                try (var d = base.fork(LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
                    for (int i = 0; i < n; i++) decoded[i] = d.decode(tokens[i]);
                    after = d.decode(tokens[n]);
                }
                for (var form : forms) {
                    try (var a = base.fork(LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
                        float[][] appended = a.append(java.util.Arrays.copyOf(tokens, n), form, rows);
                        for (int i = 0; i < n; i++) assertArrayEquals(decoded[i], appended[i], form + " append of " + n + ", token " + i);
                        assertArrayEquals(after, a.decode(tokens[n]), form + " append of " + n + ": the next decode");
                    }
                }
            }
        }
    }

    /**
     * Fast exact mode (C2.8): C2.4 decode and the portable prefill; greedy tokens equal the host argmax of its own logits
     * and repeat; appends of 1-16 tokens equal decoding them one at a time, as in default mode.
     */
    @Test void fastExactModeDecodesWithFixedOrderKernels() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] ids = prompt(600, 11);
        try (var model = LlamaModel.open(file, 1536, LlamaModel.NumericMode.FAST_EXACT)) {
            assertEquals(LlamaModel.NumericMode.FAST_EXACT, model.numericMode());
            assertEquals("decode=c24, prefill=portable", model.attentionKernels());
            int[] generated;
            try (var s = model.session()) { generated = s.generate(ids, 12, 0.0, 1); }
            try (var s = model.session()) {
                float[] logits = s.prefill(ids);
                for (int i = 0; i < generated.length; i++) {
                    assertEquals(argmax(logits), generated[i], "token " + i);
                    logits = s.decode(generated[i]);
                }
            }
            try (var s = model.session()) { assertArrayEquals(generated, s.generate(ids, 12, 0.0, 1)); }
            try (var base = model.session()) {
                base.append(ids);
                int[] tokens = prompt(17, 3);
                float[][] decoded = new float[16][];
                try (var d = base.fork(LlamaModel.PrefillPrecision.PACKED)) { for (int i = 0; i < 16; i++) decoded[i] = d.decode(tokens[i]); }
                int[] rows = new int[16];
                for (int i = 0; i < 16; i++) rows[i] = i;
                try (var a = base.fork(LlamaModel.PrefillPrecision.PACKED)) {
                    float[][] appended = a.append(java.util.Arrays.copyOf(tokens, 16), rows);
                    for (int i = 0; i < 16; i++) assertArrayEquals(decoded[i], appended[i], "fast exact append of 16, token " + i);
                }
            }
        }
    }

    /**
     * C2.6, the prefill contract: the same input with the same chunking gives the same bits, in both numeric modes. Two
     * sessions prefill the same 700 tokens (passes of 512 and 188 rows); their logits and the next three decodes are
     * equal. Another chunking (300 + 400) may differ, since C2.6 doesn't promise prefill/chunking invariance; its
     * largest logit difference is printed for the record.
     */
    @Test void sameInputAndChunkingGiveTheSameBits() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] ids = prompt(700, 13);
        for (var mode : LlamaModel.NumericMode.values()) {
            try (var model = LlamaModel.open(file, 1024, mode)) {
                float[][] first = new float[4][], second = new float[4][], other = new float[4][];
                for (float[][] run : new float[][][] {first, second}) {
                    try (var s = model.session()) {
                        run[0] = s.prefill(ids);
                        for (int i = 1; i < 4; i++) run[i] = s.decode(1000 + i);
                    }
                }
                for (int i = 0; i < 4; i++) assertArrayEquals(first[i], second[i], mode + ": same chunking, output " + i);
                try (var s = model.session()) {
                    s.append(java.util.Arrays.copyOf(ids, 300));
                    other[0] = s.append(java.util.Arrays.copyOfRange(ids, 300, 700), 399)[0];
                    for (int i = 1; i < 4; i++) other[i] = s.decode(1000 + i);
                }
                double worst = 0;
                for (int i = 0; i < 4; i++) for (int j = 0; j < first[i].length; j++) worst = Math.max(worst, Math.abs(first[i][j] - other[i][j]));
                System.out.printf("C2.6 %s: chunking 512+188 against 300+400, largest logit difference %.6f%n", mode, worst);
            }
        }
    }

    /**
     * Phase 2a exit gate, batch invariance: packed batches of 1-16 rows across sessions give every session the logits
     * of its solo computation, at 4K-class depth (a 4,000-token shared prefix), in both numeric modes.
     */
    @Test void packedBatchesOfUpToSixteenRowsEqualSoloRuns() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefix = prompt(4000, 17);
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            try (var model = LlamaModel.open(file, 8192, mode); var base = model.session()) {   // spare pages for the forks' copy-on-write
                base.append(prefix);
                for (int[] sizes : new int[][] {{1, 1}, {3, 5}, {7, 9}, {1, 15}, {4, 4, 4, 4}}) {
                    var solo = new float[sizes.length][];
                    var questions = new int[sizes.length][];
                    for (int q = 0; q < sizes.length; q++) {
                        questions[q] = prompt(sizes[q] + 1, 300 + 10 * q + sizes[q]);
                        questions[q] = java.util.Arrays.copyOfRange(questions[q], 1, sizes[q] + 1);
                        try (var alone = base.fork(precision)) { solo[q] = alone.append(questions[q], sizes[q] - 1)[0]; }
                    }
                    var forks = new java.util.ArrayList<LlamaModel.Session>();
                    var pending = new java.util.ArrayList<LlamaModel.PendingQuestion>();
                    try {
                        for (int q = 0; q < sizes.length; q++) {
                            forks.add(base.fork(precision));
                            pending.add(forks.get(q).question(questions[q]));
                        }
                        model.ingestQuestions(pending);
                        for (int q = 0; q < sizes.length; q++)
                            assertArrayEquals(solo[q], pending.get(q).finish(), mode + " packed " + java.util.Arrays.toString(sizes) + ", session " + q);
                    } finally {
                        for (var t : pending) t.close();
                        for (var f : forks) f.close();
                    }
                }
            }
        }
    }

    /**
     * Phase 2a exit gate, attention: one query row gets the same logits decoded alone, as the first row of a 3-row verify
     * pass, and packed in a batch with another session's rows, in both numeric modes.
     */
    @Test void oneQueryRowIsTheSameAloneInVerifyAndInABatch() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prefix = prompt(2000, 19);
        int token = 4242;
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = mode == LlamaModel.NumericMode.FAST_EXACT ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
            try (var model = LlamaModel.open(file, 4096, mode); var base = model.session()) {   // spare pages for the forks' copy-on-write
                base.append(prefix);
                float[] alone, verify, batched;
                try (var s = base.fork(precision)) { alone = s.decode(token); }
                try (var s = base.fork(precision)) { verify = s.append(new int[] {token, 777, 888}, 0)[0]; }
                try (var a = base.fork(precision); var b = base.fork(precision);
                     var qa = a.question(new int[] {token}); var qb = b.question(new int[] {11, 22, 33, 44, 55})) {
                    model.ingestQuestions(java.util.List.of(qa, qb));
                    batched = qa.finish();
                }
                assertArrayEquals(alone, verify, mode + ": alone against verify");
                assertArrayEquals(alone, batched, mode + ": alone against a batch");
            }
        }
    }
}
