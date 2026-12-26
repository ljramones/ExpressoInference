import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

/**
 * Phase 5x additional evidence (CPU, untimed): differential fuzz of the released EI 0.3.0 tokenizer (the oracle) against
 * the 5x candidate's tokenizer facade (delegating to Burr). Each side is loaded in its own class loader from its own jars
 * (both define org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer). Seeded; every case runs on both sides.
 * <p>
 * Encode: every input under the four option combinations (BOS on/off x special-token parsing on/off); the IDs of the
 * plain and the full encode are decoded in both display modes. Decode: random ID arrays, including special and invalid
 * IDs. A difference is any unequal result, or a failure on one side only, or failures of different kinds
 * (IllegalArgumentException, IllegalStateException, ...). Java strings cannot hold invalid UTF-8; the encode side uses
 * lone surrogates (invalid UTF-16) instead, and the decode side produces invalid UTF-8 byte sequences from token pieces.
 * <p>
 * Args: old-classpath-file new-classpath-file gguf seed encode-cases decode-cases sources-dir out-dir [plant-case].
 * Exit 0 only if no difference was found. Negative control: with plant-case N, the candidate's plain encode of case N
 * gets its last ID changed; the run must then report that difference (exit 1).
 */
public class DiffFuzz {
    static final String CLASS = "org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer";
    static final String[] CATEGORIES = {"random-scalars", "ascii-and-controls", "lone-surrogates", "long-runs",
        "mixed-scripts", "special-lookalikes", "contractions", "real-text-slices", "odd-code-points", "empty-and-tiny"};

    record Failure(Throwable t) {
        String kind() {
            if (t instanceof IllegalArgumentException) return "IllegalArgumentException";
            if (t instanceof IllegalStateException) return "IllegalStateException";
            if (t instanceof NullPointerException) return "NullPointerException";
            if (t instanceof IndexOutOfBoundsException) return "IndexOutOfBoundsException";
            return t.getClass().getName();
        }
        @Override public String toString() { return "FAILS " + kind() + ": " + t.getMessage(); }
    }

    static final class Side {
        final String name, jar; final Object tok; final Method encode, decode; final int vocab; final ClassLoader loader;
        Side(String name, Path cpFile, Path gguf) throws Exception {
            var urls = new ArrayList<URL>();
            String[] parts = Files.readString(cpFile).trim().split(":");
            for (String p : parts) urls.add(Path.of(p).toUri().toURL());
            loader = new URLClassLoader(name, urls.toArray(URL[]::new), ClassLoader.getPlatformClassLoader());
            Class<?> c = Class.forName(CLASS, true, loader);
            this.name = name;
            this.jar = Path.of(c.getProtectionDomain().getCodeSource().getLocation().toURI()).toString();
            tok = c.getMethod("load", Path.class).invoke(null, gguf);
            encode = c.getMethod("encode", String.class, boolean.class, boolean.class);
            decode = c.getMethod("decode", int[].class, boolean.class);
            vocab = (int) c.getMethod("vocabularySize").invoke(tok);
        }
        Object enc(String s, boolean bos, boolean special) { return call(encode, s, bos, special); }
        Object dec(int[] ids, boolean render) { return call(decode, ids, render); }
        private Object call(Method m, Object... a) {
            try { return m.invoke(tok, a); }
            catch (InvocationTargetException e) { return new Failure(e.getCause()); }
            catch (IllegalAccessException e) { throw new AssertionError(e); }
        }
        boolean sees(String className) {
            try { Class.forName(className, false, loader); return true; } catch (ClassNotFoundException e) { return false; }
        }
    }

    static boolean same(Object a, Object b) {
        if (a instanceof int[] x && b instanceof int[] y) return Arrays.equals(x, y);
        if (a instanceof String x && b instanceof String y) return x.equals(y);
        if (a instanceof Failure x && b instanceof Failure y) return x.kind().equals(y.kind());
        return false;
    }

    static String show(Object o) {
        if (o instanceof int[] x) return "IDs(" + x.length + ") " + Arrays.toString(Arrays.copyOf(x, Math.min(x.length, 24))) + (x.length > 24 ? "..." : "");
        if (o instanceof String s) return "TEXT " + escape(s, 120);
        return String.valueOf(o);
    }

    static String escape(String s, int max) {
        var b = new StringBuilder("\"");
        int n = 0;
        for (int i = 0; i < s.length() && n < max; n++) {
            int cp = s.codePointAt(i);
            i += Character.charCount(cp);
            if (cp >= 0x20 && cp < 0x7f && cp != '\\' && cp != '"') b.append((char) cp);
            else b.append(String.format("\\u{%x}", cp));
        }
        if (n >= max && s.codePointCount(0, s.length()) > max) b.append("...(").append(s.length()).append(" chars)");
        return b.append('"').toString();
    }

    // ---------- generators ----------
    final SplittableRandom r;
    final List<String> specials;
    final String[] texts;
    DiffFuzz(long seed, List<String> specials, String[] texts) { r = new SplittableRandom(seed); this.specials = specials; this.texts = texts; }

    int scalar() {
        int p = r.nextInt(100);
        int cp;
        if (p < 20) cp = r.nextInt(0x20, 0x7f);
        else if (p < 70) cp = r.nextInt(0x80, 0x10000);
        else if (p < 85) cp = r.nextInt(0x1F000, 0x1FB00);
        else cp = r.nextInt(0, 0x110000);
        if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0x4E00 + (cp - 0xD800);
        return cp;
    }

    String scalars(int n) { var b = new StringBuilder(); for (int i = 0; i < n; i++) b.appendCodePoint(scalar()); return b.toString(); }

    String word() {
        String[] w = {"the", "Hello", "world", "token", "GPU", "metal", "kernel", "x", "ab", "über", "naïve", "café", "日本", "Привет", "λ", "42", "3.14", "e-mail", "C++", "foo_bar"};
        return w[r.nextInt(w.length)];
    }

    String range(int lo, int hi, int n) { var b = new StringBuilder(); for (int i = 0; i < n; i++) b.appendCodePoint(r.nextInt(lo, hi + 1)); return b.toString(); }

    String generate(int cat) {
        switch (cat) {
            case 0: return scalars(r.nextInt(1, 257));
            case 1: { var b = new StringBuilder(); int n = r.nextInt(1, 513); for (int i = 0; i < n; i++) b.append((char) r.nextInt(0, 128)); return b.toString(); }
            case 2: {
                var b = new StringBuilder(r.nextBoolean() ? word() + " " + scalars(r.nextInt(0, 40)) : scalars(r.nextInt(0, 60)));
                int k = r.nextInt(1, 4);
                for (int i = 0; i < k; i++) {
                    String bad = switch (r.nextInt(4)) {
                        case 0 -> String.valueOf((char) r.nextInt(0xD800, 0xDC00));            // high alone
                        case 1 -> String.valueOf((char) r.nextInt(0xDC00, 0xE000));            // low alone
                        case 2 -> "" + (char) r.nextInt(0xDC00, 0xE000) + (char) r.nextInt(0xD800, 0xDC00); // reversed pair
                        default -> String.valueOf((char) r.nextInt(0xD800, 0xDC00)) + "a";
                    };
                    b.insert(r.nextInt(b.length() + 1), bad);
                }
                return b.toString();
            }
            case 3: {
                String run;
                int n = r.nextInt(1, 6001);
                switch (r.nextInt(7)) {
                    case 0 -> { char[] ws = {' ', '\t', '\n', '\r', 0x0B, 0x0C, 0xA0, 0x2009, 0x3000, 0x2028, 0x85}; var b = new StringBuilder(); for (int i = 0; i < n; i++) b.append(ws[r.nextInt(ws.length)]); run = b.toString(); }
                    case 1 -> run = " ".repeat(n);
                    case 2 -> { var b = new StringBuilder(); for (int i = 0; i < n; i++) b.append((char) ('0' + r.nextInt(10))); run = b.toString(); }
                    case 3 -> { int base = r.nextBoolean() ? 0xFF10 : 0x0660; var b = new StringBuilder(); for (int i = 0; i < Math.min(n, 2000); i++) b.append((char) (base + r.nextInt(10))); run = b.toString(); }
                    case 4 -> run = String.valueOf((char) "a!.-=\n".charAt(r.nextInt(6))).repeat(n);
                    case 5 -> { var b = new StringBuilder(); while (b.length() < n) b.append(word()).append(" ".repeat(r.nextInt(0, 9))).append("\n".repeat(r.nextInt(0, 4))); run = b.toString(); }
                    default -> run = "\r\n".repeat(Math.max(1, n / 2));
                }
                return (r.nextBoolean() ? word() + " " : "") + run + (r.nextBoolean() ? " " + word() : "");
            }
            case 4: {
                int[][] scripts = {{0x41, 0x24F}, {0x370, 0x3FF}, {0x400, 0x4FF}, {0x590, 0x5FF}, {0x600, 0x6FF}, {0x900, 0x97F},
                    {0xE00, 0xE7F}, {0xAC00, 0xD7A3}, {0x3040, 0x309F}, {0x30A0, 0x30FF}, {0x4E00, 0x9FFF}, {0x20000, 0x2A6DF},
                    {0x1F300, 0x1FAFF}, {0x2200, 0x22FF}, {0x2500, 0x257F}};
                String[] seps = {"", " ", "  ", "\n", ", ", "-", "'", "‍", "́"};
                var b = new StringBuilder();
                int k = r.nextInt(2, 13);
                for (int i = 0; i < k; i++) {
                    int[] s = scripts[r.nextInt(scripts.length)];
                    b.append(range(s[0], s[1], r.nextInt(1, 41)));
                    if (r.nextInt(4) == 0) b.append(range(0x300, 0x36F, r.nextInt(1, 4)));           // combining marks
                    if (r.nextInt(6) == 0) b.append("👩‍💻");                   // ZWJ sequence
                    if (r.nextInt(8) == 0) b.append("🇨🇦");                         // flag
                    if (r.nextInt(8) == 0) b.append("👍🏽");                         // skin tone
                    b.append(seps[r.nextInt(seps.length)]);
                }
                return b.toString();
            }
            case 5: {
                var b = new StringBuilder();
                int k = r.nextInt(1, 6);
                for (int i = 0; i < k; i++) {
                    String s = specials.get(r.nextInt(specials.size()));
                    s = switch (r.nextInt(12)) {
                        case 0, 1, 2 -> s;
                        case 3 -> s.substring(1);
                        case 4 -> s.substring(0, s.length() - 1);
                        case 5 -> s.replace("|", " | ");
                        case 6 -> s.toUpperCase();
                        case 7 -> s.replace('|', '｜');
                        case 8 -> "<" + s;
                        case 9 -> s.substring(0, r.nextInt(1, s.length()));
                        case 10 -> "<|reserved_special_token_" + r.nextInt(240, 100000) + "|>";
                        default -> s + specials.get(r.nextInt(specials.size()));
                    };
                    String glue = switch (r.nextInt(4)) { case 0 -> ""; case 1 -> " "; case 2 -> "\n"; default -> word(); };
                    b.append(glue).append(s);
                }
                if (r.nextBoolean()) b.append(word());
                return b.toString();
            }
            case 6: {
                String[] tails = {"s", "t", "re", "ve", "m", "ll", "d", "S", "T", "RE", "VE", "M", "LL", "D", "", "'", "s's"};
                char[] q = {'\'', '’', '`', '\''};
                var b = new StringBuilder();
                int k = r.nextInt(1, 15);
                for (int i = 0; i < k; i++) {
                    if (r.nextInt(3) > 0) b.append(word());
                    b.append(q[r.nextInt(q.length)]).append(tails[r.nextInt(tails.length)]);
                    b.append(r.nextInt(3) == 0 ? "" : " ");
                }
                return b.toString();
            }
            case 7: {
                String t = texts[r.nextInt(texts.length)];
                int cps = t.codePointCount(0, t.length());
                int len = r.nextInt(1, Math.min(3000, cps) + 1);
                int start = r.nextInt(0, cps - len + 1);
                var b = new StringBuilder(t.substring(t.offsetByCodePoints(0, start), t.offsetByCodePoints(0, start + len)));
                if (r.nextBoolean()) {
                    int m = r.nextInt(1, 6);
                    for (int i = 0; i < m && b.length() > 0; i++) {
                        int at = r.nextInt(b.length());
                        if (Character.isSurrogate(b.charAt(at))) continue;
                        switch (r.nextInt(3)) {
                            case 0 -> b.insert(at, Character.toChars(scalar()));
                            case 1 -> b.deleteCharAt(at);
                            default -> b.setCharAt(at, Character.isUpperCase(b.charAt(at)) ? Character.toLowerCase(b.charAt(at)) : Character.toUpperCase(b.charAt(at)));
                        }
                    }
                }
                return b.toString();
            }
            case 8: {
                int[][] odd = {{0x0, 0x1F}, {0x7F, 0x9F}, {0xFEFF, 0xFEFF}, {0x200B, 0x200F}, {0x2060, 0x2064}, {0xFE00, 0xFE0F},
                    {0xE0100, 0xE01EF}, {0xE0000, 0xE007F}, {0xFDD0, 0xFDEF}, {0xFFFE, 0xFFFF}, {0x1FFFE, 0x1FFFF}, {0x10FFFE, 0x10FFFF},
                    {0xE000, 0xF8FF}, {0xFFFD, 0xFFFD}, {0xF0000, 0xF00FF}};
                var b = new StringBuilder();
                int k = r.nextInt(1, 40);
                for (int i = 0; i < k; i++) {
                    if (r.nextBoolean()) b.append(word());
                    int[] s = odd[r.nextInt(odd.length)];
                    b.append(range(s[0], s[1], r.nextInt(1, 4)));
                }
                return b.toString();
            }
            default: {
                String[] pool = {"", " ", "\n", "\t", "a", "A", "'", "''", "0", "00", "000", "0000", " ", "﻿", "<", "|", ">", "<|", "|>", "<||>", "\r", "\r\n", " \n ", "  "};
                var b = new StringBuilder();
                int k = r.nextInt(0, 4);
                for (int i = 0; i < k; i++) b.append(r.nextInt(5) == 0 ? specials.get(r.nextInt(specials.size())) : pool[r.nextInt(pool.length)]);
                return b.toString();
            }
        }
    }

    int[] randomIds(int vocab) {
        int n = r.nextInt(1, 65);
        int[] ids = new int[n];
        for (int i = 0; i < n; i++) {
            int p = r.nextInt(100);
            ids[i] = p < 10 ? r.nextInt(128000, vocab) : p < 20 ? r.nextInt(0, 256) : r.nextInt(0, vocab);
        }
        if (r.nextInt(50) == 0) {
            int[] bad = {-1, vocab, vocab + 7, Integer.MIN_VALUE, Integer.MAX_VALUE};
            ids[r.nextInt(n)] = bad[r.nextInt(bad.length)];
        }
        return ids;
    }

    // ---------- run ----------
    public static void main(String[] a) throws Exception {
        Path gguf = Path.of(a[2]);
        long seed = Long.parseLong(a[3]);
        int encodeCases = Integer.parseInt(a[4]), decodeCases = Integer.parseInt(a[5]);
        Path src = Path.of(a[6]), out = Files.createDirectories(Path.of(a[7]));
        int plant = a.length > 8 ? Integer.parseInt(a[8]) : -1;
        long t0 = System.nanoTime();
        var oldSide = new Side("ei-0.3.0", Path.of(a[0]), gguf);
        var newSide = new Side("ei-5x-candidate", Path.of(a[1]), gguf);
        var report = new StringBuilder();
        java.util.function.Consumer<String> say = s -> { System.out.println(s); report.append(s).append('\n'); };
        say.accept("old side: " + oldSide.jar + " sha256 " + sha(Files.readAllBytes(Path.of(oldSide.jar))) + "; sees Burr: " + oldSide.sees("org.dynamisengine.burr.Tokenizer"));
        say.accept("new side: " + newSide.jar + " sha256 " + sha(Files.readAllBytes(Path.of(newSide.jar))) + "; sees Burr: " + newSide.sees("org.dynamisengine.burr.Tokenizer"));
        if (oldSide.sees("org.dynamisengine.burr.Tokenizer") || !newSide.sees("org.dynamisengine.burr.Tokenizer"))
            throw new IllegalStateException("The two sides are not isolated as intended");
        if (oldSide.vocab != newSide.vocab) throw new IllegalStateException("Vocabulary sizes differ");

        var specials = new ArrayList<String>();
        for (int id = 128000; id < oldSide.vocab; id++) specials.add((String) oldSide.dec(new int[] {id}, true));
        String[] texts = {Files.readString(src.resolve("README.md")), Files.readString(src.resolve("docs_primitives.md")),
            Files.readString(src.resolve("docs_compute-runtime.md")), Files.readString(src.resolve("docs_roadmap.md"))};
        if (plant >= 0) say.accept("NEGATIVE CONTROL: one ID changed in the candidate's plain encode of case " + plant);
        say.accept("seed " + seed + "; encode cases " + encodeCases + "; decode cases " + decodeCases + "; specials " + specials.size()
            + " (e.g. " + specials.get(0) + ", " + specials.get(9) + ")");

        var fuzz = new DiffFuzz(seed, specials, texts);
        long[] perCat = new long[CATEGORIES.length], perCatChars = new long[CATEGORIES.length];
        long comparisons = 0, failuresBoth = 0, differences = 0, ids = 0;
        var diffs = new ArrayList<String>();
        boolean[][] combos = {{false, false}, {true, false}, {false, true}, {true, true}};
        for (int i = 0; i < encodeCases; i++) {
            int cat = i % CATEGORIES.length;
            String s = fuzz.generate(cat);
            perCat[cat]++; perCatChars[cat] += s.length();
            Object[] mine = new Object[4];
            for (int c = 0; c < 4; c++) {
                Object x = oldSide.enc(s, combos[c][0], combos[c][1]), y = newSide.enc(s, combos[c][0], combos[c][1]);
                if (i == plant && c == 0 && y instanceof int[] yi && yi.length > 0) { yi = yi.clone(); yi[yi.length - 1] ^= 1; y = yi; }
                comparisons++;
                if (x instanceof Failure && y instanceof Failure) failuresBoth++;
                if (x instanceof int[] xi) ids += xi.length;
                if (!same(x, y)) { differences++; if (diffs.size() < 50) diffs.add("encode " + CATEGORIES[cat] + " #" + i + " bos=" + combos[c][0] + " special=" + combos[c][1] + " input " + escape(s, 200) + "\n    0.3.0: " + show(x) + "\n    5x:    " + show(y)); }
                mine[c] = x;
            }
            for (int c : new int[] {0, 3}) {
                if (!(mine[c] instanceof int[] e)) continue;
                for (boolean render : new boolean[] {false, true}) {
                    Object x = oldSide.dec(e, render), y = newSide.dec(e, render);
                    comparisons++;
                    if (!same(x, y)) { differences++; if (diffs.size() < 50) diffs.add("decode-of-encode " + CATEGORIES[cat] + " #" + i + " render=" + render + " ids " + show(e) + "\n    0.3.0: " + show(x) + "\n    5x:    " + show(y)); }
                }
            }
            if ((i + 1) % 25_000 == 0) System.out.printf("  %d encode cases, %d comparisons, %d differences, %.0f s%n", i + 1, comparisons, differences, (System.nanoTime() - t0) * 1e-9);
        }
        long decodeFailuresBoth = 0;
        for (int i = 0; i < decodeCases; i++) {
            int[] e = fuzz.randomIds(oldSide.vocab);
            for (boolean render : new boolean[] {false, true}) {
                Object x = oldSide.dec(e, render), y = newSide.dec(e, render);
                comparisons++;
                if (x instanceof Failure && y instanceof Failure) decodeFailuresBoth++;
                if (!same(x, y)) { differences++; if (diffs.size() < 50) diffs.add("decode random #" + i + " render=" + render + " ids " + show(e) + "\n    0.3.0: " + show(x) + "\n    5x:    " + show(y)); }
            }
        }
        for (int c = 0; c < CATEGORIES.length; c++) say.accept(String.format("category %-18s %7d inputs, %10d chars", CATEGORIES[c], perCat[c], perCatChars[c]));
        say.accept("encode cases " + encodeCases + " x 4 option sets; decode-of-encode in 2 display modes; random decode cases " + decodeCases + " x 2 display modes");
        say.accept("comparisons " + comparisons + "; IDs produced by 0.3.0 " + ids + "; inputs refused by both sides (same kind) " + failuresBoth
            + "; random decodes refused by both " + decodeFailuresBoth);
        say.accept("DIFFERENCES " + differences);
        for (String d : diffs) say.accept("  " + d);
        say.accept(String.format("elapsed %.1f s", (System.nanoTime() - t0) * 1e-9));
        say.accept(differences == 0 ? "DIFFERENTIAL FUZZ: PASS (no difference)" : "DIFFERENTIAL FUZZ: FAIL");
        Files.writeString(out.resolve("result.txt"), report.toString());
        System.exit(differences == 0 ? 0 : 1);
    }

    static String sha(byte[] b) throws Exception { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b)); }
}
