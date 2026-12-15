package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfSystemProperty;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The sampler race's engine-level stress (phase3/sampler-race-2026-12-14.md, T3; the maintainer's rule of 2026-12-14
 * 13:50 and 14:05). Pipelined decode with the retirement-window hook on ({@code expresso.test.retirementWindow}, set
 * here before the model opens): every pipelined step waits until the step in flight has signalled its end-of-step fence,
 * then encodes its draw, so the draw's sampler slot is chosen while the step in flight is past its fences but not yet
 * retired by DynamisGPU. Before the fix that reused the slot and threw; with it the slot is skipped.
 * <p>
 * Cases: the 4K capture prompt ({@code expresso.samplerStress.prompt4k}, default the fixture's {@code 4k/tokens.csv}, its
 * first 4096 tokens) and a short prompt, each greedy and at T 0.8 with a fixed seed, 200 new tokens (pages taken, so rule-1
 * drains), and a stop run per case (rule 3). Each case's unpipelined run is the reference; the pipelined runs repeat 5
 * times on fresh sessions of one model, so the sampler's ring carries over. Asserts:
 * <ol>
 *   <li>no exception, and the model still open after every run;</li>
 *   <li>every pipelined run equals the unpipelined run: the same tokens, the same session length, and a next-turn
 *       append whose every logit row is bit-identical (so the repeats are byte-identical to each other too);</li>
 *   <li>steps went ahead (within PipelinedGenerateHardwareTest's bounds) and the hook waited;</li>
 *   <li>the ring skipped slots (RingStats {@code skipped} > 0: the window was hit), and after the first repeat its
 *       allocations and fallbacks don't change (steady state allocates nothing).</li>
 * </ol>
 * With {@code -Dexpresso.samplerStress.dir=DIR} the run records each case's digest (tokens, length, next-turn logits);
 * a fresh JVM with {@code -Dexpresso.samplerStress.fresh=true} and the same DIR runs each case pipelined once, first
 * thing after the model opens (a cold JIT, as the qualification's fresh process per run), and asserts the same digests.
 * Opt-in: {@code -Dnnjava.test.gguf=MODEL -Dexpresso.samplerStress=true}.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
@EnabledIfSystemProperty(named = "expresso.samplerStress", matches = "true")
class PipelinedSamplerStressTest {
    private static final int PAGE = 64, NEW_TOKENS = 200, REPEATS = 5, CAPACITY = 4608, PROMPT_4K = 4096;
    private static final long SEED = 20261214L;
    private static final LlamaModel.NumericMode MODE = LlamaModel.NumericMode.DEFAULT;
    private static final LlamaModel.PrefillPrecision PRECISION = LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;

    private record Case(String name, int[] prompt, double temperature) {}

    /** The outcome of one request: the tokens, the length after, and the next turn's logits. */
    private record Turn(int[] tokens, int length, List<float[]> next) {}

    private static int[] shortPrompt() {
        var r = new SplittableRandom(11);
        int[] ids = new int[150];
        ids[0] = 128000;
        for (int i = 1; i < ids.length; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    /** The 4K capture's prompt: the first 4096 input tokens of its tokens.csv (position,input_token). */
    private static int[] capturePrompt() throws IOException {
        var path = Path.of(System.getProperty("expresso.samplerStress.prompt4k",
                System.getProperty("user.home") + "/actions-runner/fixtures/expresso/4k/tokens.csv"));
        assertTrue(Files.isRegularFile(path), "MISSING INPUT: the 4K capture's tokens " + path);
        int[] ids = new int[PROMPT_4K];
        int n = 0;
        for (String line : Files.readAllLines(path)) {
            if (line.isBlank() || line.startsWith("position")) continue;
            String[] f = line.split(",");
            assertEquals(n, Integer.parseInt(f[0].trim()), "tokens.csv positions in order");
            ids[n++] = Integer.parseInt(f[1].trim());
            if (n == PROMPT_4K) break;
        }
        assertEquals(PROMPT_4K, n, "the 4K capture holds 4096 prompt tokens");
        return ids;
    }

    private static List<Case> cases() throws IOException {
        int[] capture = capturePrompt(), small = shortPrompt();
        return List.of(new Case("4k-t0.8", capture, 0.8), new Case("4k-greedy", capture, 0),
                new Case("short-t0.8", small, 0.8), new Case("short-greedy", small, 0));
    }

    private static LlamaModel open() throws IOException {
        System.setProperty("expresso.test.retirementWindow", "true");   // read when the graph is created
        try {
            return LlamaModel.open(Path.of(System.getProperty("nnjava.test.gguf")), CAPACITY, MODE);
        } finally {
            System.clearProperty("expresso.test.retirementWindow");
        }
    }

    private static Turn turn(LlamaModel model, boolean pipelined, Case c, int... stops) {
        model.pipelineGenerate(pipelined);
        assertEquals(pipelined, model.pipelinesGenerate());
        try (var s = model.openSession(PRECISION)) {
            int[] tokens = s.generate(c.prompt(), NEW_TOKENS, c.temperature(), SEED, (LogitBias) null, stops);
            if (pipelined) {
                int ahead = s.stepsSubmittedAhead(), n = tokens.length;
                assertTrue(ahead <= n && ahead >= n - 2 - n / PAGE, c.name() + ": steps submitted ahead: " + ahead + " of " + n);
            }
            int length = s.position();
            int[] nextTurn = new int[24];
            nextTurn[0] = 2000;
            for (int i = 1; i < nextTurn.length; i++) nextTurn[i] = 3000 + 7 * i;
            var rows = new ArrayList<float[]>(List.of(s.append(nextTurn, IntStream.range(0, nextTurn.length).toArray())));
            assertDoesNotThrow(() -> model.kvUsage(), c.name() + ": the model is still open");
            return new Turn(tokens, length, rows);
        }
    }

    private static void assertSameTurn(String what, Turn a, Turn b) {
        assertArrayEquals(a.tokens(), b.tokens(), what + ": tokens");
        assertEquals(a.length(), b.length(), what + ": session length");
        assertEquals(a.next().size(), b.next().size(), what + ": next-turn rows");
        for (int i = 0; i < a.next().size(); i++) assertArrayEquals(a.next().get(i), b.next().get(i), what + ": next turn, row " + i);
    }

    /** SHA-256 over the tokens, the length and every next-turn logit's bits. */
    private static String digest(Turn t) {
        try {
            var md = MessageDigest.getInstance("SHA-256");
            var b = ByteBuffer.allocate(4 * (t.tokens().length + 1)).order(ByteOrder.LITTLE_ENDIAN);
            for (int x : t.tokens()) b.putInt(x);
            b.putInt(t.length());
            md.update(b.array());
            for (float[] row : t.next()) {
                var r = ByteBuffer.allocate(4 * row.length).order(ByteOrder.LITTLE_ENDIAN);
                for (float f : row) r.putInt(Float.floatToRawIntBits(f));
                md.update(r.array());
            }
            return HexFormat.of().formatHex(md.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * The first token at index >= min(50, n / 2) that hasn't occurred before it: stopping there runs rule 3. -1 if there is
     * none, which is allowed only when the run itself ended on an end-of-generation token (also rule 3).
     */
    private static int stopIndex(Case c, int[] tokens) {
        for (int j = Math.min(50, tokens.length / 2); j < tokens.length - 1; j++) {
            int t = tokens[j];
            if (!LlamaModel.isEndOfGeneration(t) && IntStream.range(0, j).noneMatch(i -> tokens[i] == t)) return j;
        }
        assertTrue(tokens.length > 0 && tokens.length < NEW_TOKENS && LlamaModel.isEndOfGeneration(tokens[tokens.length - 1]),
                c.name() + ": no stop candidate in " + tokens.length + " tokens, and the run did not end on end of generation");
        return -1;
    }

    @Test
    @DisabledIfSystemProperty(named = "expresso.samplerStress.fresh", matches = "true")
    void pipelinedDecodeThroughTheRetirementWindowEqualsUnpipelinedEveryRepeat() throws IOException {
        var cases = cases();
        var report = new StringBuilder();
        try (var model = open()) {
            // the references: each case unpipelined, then its stop run unpipelined
            var main = new LinkedHashMap<String, Turn>();
            var stop = new LinkedHashMap<String, Turn>();
            var stopToken = new LinkedHashMap<String, Integer>();
            for (var c : cases) {
                var ref = turn(model, false, c);
                main.put(c.name(), ref);
                int j = stopIndex(c, ref.tokens());
                if (j >= 0) {
                    stopToken.put(c.name(), ref.tokens()[j]);
                    var stopped = turn(model, false, c, ref.tokens()[j]);
                    assertEquals(j + 1, stopped.tokens().length, c.name() + ": the stop run stopped on token " + j);
                    stop.put(c.name(), stopped);
                }
                report.append(String.format("T3 case %s: %d tokens%s; %s%n", c.name(), ref.tokens().length,
                        ref.tokens().length < NEW_TOKENS ? " (ended by end of generation: rule 3)" : "",
                        j >= 0 ? "stop run on token " + j + " (id " + ref.tokens()[j] + ")" : "no separate stop run"));
            }
            assertFalse(stop.isEmpty(), "at least one case has a separate stop run");
            Steady steady = null;
            for (int r = 0; r < REPEATS; r++) {
                for (var c : cases) {
                    assertSameTurn(c.name() + " repeat " + r, main.get(c.name()), turn(model, true, c));
                    if (stop.containsKey(c.name()))
                        assertSameTurn(c.name() + " stop, repeat " + r, stop.get(c.name()), turn(model, true, c, stopToken.get(c.name())));
                }
                var ring = model.samplerRing();
                report.append(String.format("T3 repeat %d: ring %s; hook waits %d%n", r, ring, model.retirementWindowWaits()));
                if (steady == null) steady = new Steady(ring.allocations(), ring.fallbacks());
                else {
                    assertEquals(steady.allocations(), ring.allocations(), "repeat " + r + ": the ring allocates nothing after the first repeat");
                    assertEquals(steady.fallbacks(), ring.fallbacks(), "repeat " + r + ": the ring never falls back after the first repeat");
                }
            }
            var ring = model.samplerRing();
            assertTrue(model.retirementWindowWaits() > 0, "the retirement-window hook waited");
            System.out.print(report);
            System.out.printf("T3 VERDICT: %d cases x (1 + %d) runs and their stop runs bit-identical; ring %s; hook waits %d%n",
                    cases.size(), REPEATS, ring, model.retirementWindowWaits());
            assertTrue(ring.skipped() > 0, "the ring skipped a slot past its fence but not yet retired (the window was hit): " + ring);
            record(main);
        }
    }

    /** The ring counters a repeat must keep. */
    private record Steady(long allocations, long fallbacks) {}

    private static void record(Map<String, Turn> main) throws IOException {
        String dir = System.getProperty("expresso.samplerStress.dir", "");
        if (dir.isEmpty()) return;
        var p = new Properties();
        main.forEach((name, t) -> p.setProperty(name, digest(t)));
        Files.createDirectories(Path.of(dir));
        try (Writer w = Files.newBufferedWriter(Path.of(dir, "turns.properties"))) { p.store(w, "T3 pipelined-sampler stress: per-case digests"); }
        System.out.println("T3 recorded " + p.size() + " case digests in " + dir);
    }

    @Test
    @EnabledIfSystemProperty(named = "expresso.samplerStress.fresh", matches = "true")
    void aFreshJvmsPipelinedRunsEqualTheRecordedOnes() throws IOException {
        var file = Path.of(System.getProperty("expresso.samplerStress.dir", "") , "turns.properties");
        assertTrue(Files.isRegularFile(file), "MISSING INPUT: " + file + " (run the repeats with expresso.samplerStress.dir first)");
        var expected = new Properties();
        try (Reader r = Files.newBufferedReader(file)) { expected.load(r); }
        var cases = cases();
        try (var model = open()) {
            for (var c : cases) {   // the 4K case at T 0.8 first, straight after the model opens
                String want = expected.getProperty(c.name());
                assertNotNull(want, "MISSING INPUT: no recorded digest for " + c.name());
                assertEquals(want, digest(turn(model, true, c)), c.name() + ": a fresh JVM's pipelined run equals the recorded runs");
            }
            var ring = model.samplerRing();
            System.out.printf("T3 FRESH VERDICT: %d cases equal the recorded digests; ring %s; hook waits %d%n",
                    cases.size(), ring, model.retirementWindowWaits());
            assertTrue(model.retirementWindowWaits() > 0, "the retirement-window hook waited");
        }
    }
}
