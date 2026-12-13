package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.List;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3 decode pipelining (design note 1R; the maintainer's review of 2026-12-12 20:20). Gates, in both numeric modes:
 * <ul>
 *   <li>the device gather's FP16 embedding equals the host's, byte for byte, for every token id (every block of
 *       token_embd);</li>
 *   <li>pipelined generate() equals unpipelined: the same tokens, the same session length, and a next-turn append
 *       whose every logit row is bit-identical. Cases:
 *       <ul>
 *         <li>the token limit (rule 2);</li>
 *         <li>stops at several positions: on the last slot of a page, on the first slot of a page, and in mid-page
 *             (rule 3);</li>
 *         <li>a stop in a fork that shares its parent's partly filled page;</li>
 *         <li>a logit bias and mask;</li>
 *         <li>pools growing mid-generation (rule 1: drain, then grow).</li>
 *       </ul></li>
 * </ul>
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class PipelinedGenerateHardwareTest {
    private static final int PAGE = 64;

    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    private static int[] all(int n) { return IntStream.range(0, n).toArray(); }

    private static LlamaModel.PrefillPrecision precision(LlamaModel.NumericMode mode) {
        return mode == LlamaModel.NumericMode.FAST_EXACT ? LlamaModel.PrefillPrecision.PACKED : LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
    }

    @Test void theGatheredEmbeddingEqualsTheHostsForEveryToken() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            try (var model = LlamaModel.open(file, 1024, mode)) {
                int chunk = 4096, checked = 0;
                for (int first = 0; first < MetalGraph.VOCAB; first += chunk) {
                    int[] ids = IntStream.range(first, Math.min(MetalGraph.VOCAB, first + chunk)).toArray();
                    byte[] gathered = model.gatherEmbeddings(ids);
                    for (int t = 0; t < ids.length; t++) {
                        byte[] host = model.hostEmbedding(ids[t]);
                        if (!Arrays.equals(host, 0, host.length, gathered, t * host.length, (t + 1) * host.length))
                            fail(mode + ": token " + ids[t] + "'s gathered FP16 row differs from the host's");
                        checked++;
                    }
                }
                assertEquals(MetalGraph.VOCAB, checked);
                System.out.printf("embedding gather %s: %d token rows byte-identical to the host path%n", mode, checked);
            }
        }
    }

    /** The outcome of one request, compared field by field: the tokens, the length after, and the next turn's logits. */
    private record Turn(int[] tokens, int length, List<float[]> next) {}

    private static Turn turn(LlamaModel model, LlamaModel.Session s, boolean pipelined, int[] prompt, int max, long seed,
                             LogitBias bias, int... stops) {
        model.pipelineGenerate(pipelined);
        assertEquals(pipelined, model.pipelinesGenerate());
        int[] tokens = s.generate(prompt, max, 0.7, seed, bias, stops);
        if (pipelined) {
            // every step goes ahead except the last (limit or stop) and those taking a page (rule 1: one per 64 tokens)
            int ahead = s.stepsSubmittedAhead(), n = tokens.length;
            assertTrue(ahead <= n && ahead >= n - 2 - n / PAGE, "steps submitted ahead: " + ahead + " of " + n);
        }
        int length = s.position();
        int[] nextTurn = prompt(24, seed + 99);
        nextTurn[0] = 2000 + (int) (seed % 1000);
        var rows = new ArrayList<float[]>(List.of(s.append(nextTurn, all(nextTurn.length))));
        return new Turn(tokens, length, rows);
    }

    private static void assertSameTurn(String what, Turn a, Turn b) {
        assertArrayEquals(a.tokens(), b.tokens(), what + ": tokens");
        assertEquals(a.length(), b.length(), what + ": session length");
        assertEquals(a.next().size(), b.next().size());
        for (int i = 0; i < a.next().size(); i++) assertArrayEquals(a.next().get(i), b.next().get(i), what + ": next turn, row " + i);
    }

    /** Runs the same request on two fresh sessions over the same prefix, unpipelined then pipelined, and compares. */
    private static Turn[] pair(LlamaModel model, LlamaModel.PrefillPrecision precision, int[] prefix, int[] prompt, int max, long seed,
                               LogitBias bias, int... stops) {
        var out = new Turn[2];
        for (int k = 0; k < 2; k++) {
            try (var s = model.openSession(precision)) {
                if (prefix.length > 0) s.append(prefix);
                out[k] = turn(model, s, k == 1, prompt, max, seed, bias, stops);
            }
        }
        return out;
    }

    @Test void pipelinedGenerateEqualsUnpipelinedInBothModes() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        for (var mode : LlamaModel.NumericMode.values()) {
            var precision = precision(mode);
            try (var model = LlamaModel.open(file, 4096, mode)) {
                // rule 2: the token limit, no stop
                int[] prompt = prompt(150, 11);
                var limit = pair(model, precision, new int[0], prompt, 40, 7L, null);
                assertEquals(40, limit[0].tokens().length);
                assertSameTurn(mode + " limit", limit[0], limit[1]);

                // rule 3: stops. The prompt is sized so that token j = 20 is appended on the wanted page slot
                // (position prompt + j); a free run gives the tokens, and its token 20 becomes the stop, provided it
                // first occurs at 20 (else the next prompt seed). Slots: a page's last, a page's first, mid-page.
                for (int slot : new int[] {PAGE - 1, 0, 37}) {
                    int j = 20, length = 3 * PAGE + Math.floorMod(slot - j, PAGE);
                    int[] p = null;
                    int stopToken = -1;
                    for (long seed = 13; seed < 40 && p == null; seed++) {
                        int[] candidate = prompt(length, seed);
                        int[] free = pair(model, precision, new int[0], candidate, 60, 9L, null)[0].tokens();
                        if (free.length > j && IntStream.range(0, j).noneMatch(i -> free[i] == free[j])) {
                            p = candidate;
                            stopToken = free[j];
                        }
                    }
                    assertNotNull(p, "a prompt whose token 20 is new");
                    var stop = pair(model, precision, new int[0], p, 60, 9L, null, stopToken);
                    assertEquals(j + 1, stop[0].tokens().length, "stopped on token 20");
                    assertEquals((length + j) % PAGE, slot, "the stop token's position is on the page slot");
                    assertSameTurn(mode + " stop at page slot " + slot, stop[0], stop[1]);
                }

                // a stop in a fork that shares its parent's partly filled page (each measured fork fresh from the parent)
                try (var base = model.openSession(precision)) {
                    base.append(prompt(PAGE * 2 + 10, 17));   // a partial third page
                    int[] free;
                    try (var f = base.fork(precision)) {
                        model.pipelineGenerate(false);
                        free = f.generate(new int[] {3000}, 30, 0.7, 21L);
                    }
                    var forked = new Turn[2];
                    for (int k = 0; k < 2; k++) {
                        try (var f = base.fork(precision)) {
                            forked[k] = turn(model, f, k == 1, new int[] {3000}, 30, 21L, null, free[12]);
                        }
                    }
                    assertTrue(forked[0].tokens().length <= 13, "the fork stopped");
                    assertSameTurn(mode + " fork stop", forked[0], forked[1]);
                }

                // a logit bias and mask
                var masked = new BitSet();
                for (int t = 0; t < 30000; t += 3) masked.set(t);
                float[] b = new float[MetalGraph.VOCAB];
                for (int t = 0; t < b.length; t++) b[t] = (t % 7) * 0.25f;
                var biased = pair(model, precision, new int[0], prompt(120, 19), 32, 5L, LogitBias.of(b, masked));
                assertSameTurn(mode + " bias", biased[0], biased[1]);
            }

            // rule 1: pools that grow mid-generation (drain, then grow), against a model that reserves up front
            Turn reserved, grown;
            List<LlamaModel.KvGrowth> growths;
            try (var model = LlamaModel.open(file, 4096, mode); var s = model.openSession(precision)) {
                reserved = turn(model, s, false, prompt(200, 23), 120, 3L, null);
            }
            try (var model = LlamaModel.openGrowing(file, 4096, 256, mode); var s = model.openSession(precision)) {
                grown = turn(model, s, true, prompt(200, 23), 120, 3L, null);
                growths = model.kvGrowths();
            }
            assertFalse(growths.isEmpty(), "the pools grew during the pipelined generation");
            assertSameTurn(mode + " growth", reserved, grown);
            System.out.printf("pipelined generate %s: limit, stops on page slots 63/0/37, fork stop, bias, growth (%d) all bit-identical%n",
                    mode, growths.size());
        }
    }
}
