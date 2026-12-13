package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 2b gate, KV admission under a ceiling (Larry, 2026-12-12): an idle engine holds only its initial pools; under a
 * 100 GB KV ceiling, 150 sessions at 4K and then 20 at 32K are admitted (pages reserved, no KV written); past the
 * ceiling, admission refuses with {@link KvCapacityException}, nothing changes, and the model stays usable. Admitted
 * pages change no bit: a session with admitted pages, and a fork written after its parent admitted pages, give the
 * logits of plain sessions. Allocates up to the ceiling: run it with no timing work on the machine.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
@EnabledIfSystemProperty(named = "expresso.test.admission", matches = "true")   // allocates up to 100 GB: run by hand, not in CI
class KvAdmissionHardwareTest {
    static final long CEILING = 100_000_000_000L;

    private static int[] prompt(int n, long seed) {
        var r = new SplittableRandom(seed);
        int[] ids = new int[n];
        ids[0] = 128000;
        for (int i = 1; i < n; i++) ids[i] = 1000 + r.nextInt(20000);
        return ids;
    }

    @Test void admissionUnderA100GbCeiling() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        var precision = LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION;
        int ceilingPages = Math.toIntExact(CEILING / MetalGraph.PAGE_BYTES);
        int[] prefix = prompt(300, 9), tail = Arrays.copyOfRange(prompt(17, 10), 1, 17);
        int[] all = IntStream.range(0, 16).toArray();
        int[] tail64 = Arrays.copyOfRange(prompt(65, 12), 1, 65), tail3 = Arrays.copyOfRange(prompt(17, 13), 1, 17);
        int[] all64 = IntStream.range(0, 64).toArray();
        try (var model = LlamaModel.openGrowing(file, 32768, 256, CEILING, LlamaModel.NumericMode.DEFAULT)) {
            assertEquals(4, model.kvUsage().poolPages(), "an idle engine holds only its initial pools");

            // admitted pages change no bit
            float[][] plain, plain64, plainMore;
            float[] plainLast;
            try (var u = model.openSession(precision)) {
                plainLast = u.append(prefix, 299)[0];
                plain = u.append(tail, all);
            }
            try (var u = model.openSession(precision)) {
                u.append(prefix);
                plain64 = u.append(tail64, all64);
            }
            try (var u = model.openSession(precision)) {
                u.append(prefix);
                u.append(tail, all);
                plainMore = u.append(tail3, all);
            }
            try (var s = model.openSession(precision)) {
                s.admit(1000);
                assertArrayEquals(plainLast, s.append(prefix, 299)[0], "a session with admitted pages");
            }
            try (var base = model.openSession(precision)) {
                base.append(prefix);                 // 300 tokens: a partly filled page
                base.admit(500);                     // admitted pages after it
                try (var f = base.fork(precision)) {
                    float[][] forked = f.append(tail, all);   // copy-on-write of the shared partial page
                    for (int i = 0; i < 16; i++) assertArrayEquals(plain[i], forked[i], "fork after admission, row " + i);
                    // the parent writes 64 rows: through its partial page into its admitted pages, while the fork lives
                    float[][] parent = base.append(tail64, all64);
                    for (int i = 0; i < 64; i++) assertArrayEquals(plain64[i], parent[i], "parent into its admitted pages, row " + i);
                    // the fork never held those pages as data: its next rows are an unforked session's
                    float[][] more = f.append(tail3, all);
                    for (int i = 0; i < 16; i++) assertArrayEquals(plainMore[i], more[i], "fork after the parent wrote its admitted pages, row " + i);
                }
            }

            var sessions = new ArrayList<LlamaModel.Session>();
            try {
                long t0 = System.nanoTime();
                for (int i = 0; i < 150; i++) { var s = model.openSession(precision); sessions.add(s); s.admit(4096); }
                var u = model.kvUsage();
                System.out.printf("kv admission: 150 sessions at 4K admitted in %.1f s; pool %d pages (%.1f GB), %d used; growths %s%n",
                        (System.nanoTime() - t0) / 1e9, u.poolPages(), u.poolPages() * (double) MetalGraph.PAGE_BYTES / 1e9, u.usedPages(), model.kvGrowths());
                assertTrue(u.usedPages() >= 150 * 64);
                for (var s : sessions) s.close();
                sessions.clear();

                for (int i = 0; i < 20; i++) { var s = model.openSession(precision); sessions.add(s); s.admit(32768); }
                u = model.kvUsage();
                System.out.printf("kv admission: 20 sessions at 32K admitted; pool %d pages (%.1f GB), %d used%n",
                        u.poolPages(), u.poolPages() * (double) MetalGraph.PAGE_BYTES / 1e9, u.usedPages());

                KvCapacityException refused = null;
                int more = 0;
                while (refused == null) {
                    var s = model.openSession(precision);
                    sessions.add(s);
                    try { s.admit(32768); more++; } catch (KvCapacityException e) { refused = e; }
                }
                int before = model.kvUsage().usedPages();
                System.out.printf("kv admission: %d more 32K sessions fit, then refused: %s%n", more, refused.getMessage());
                assertEquals(ceilingPages / 512 - 20, more, "the refusal comes exactly at the ceiling");
                assertEquals(ceilingPages, refused.ceilingPages());
                assertTrue(model.kvUsage().poolPages() <= ceilingPages, "the pools never pass the ceiling");
                var last = sessions.getLast();
                assertThrows(KvCapacityException.class, () -> last.admit(32768));
                assertEquals(before, model.kvUsage().usedPages(), "a refused admission changes nothing");
                // the refused session is still usable for what fits
                assertArrayEquals(plainLast, last.append(prefix, 299)[0], "the model stays usable after a refusal");
            } finally {
                for (var s : sessions) s.close();
            }
        }
    }
}
