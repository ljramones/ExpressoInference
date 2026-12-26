import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;

import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/**
 * Phase 5x, Gate A on the released EI 0.3.0 tokenizer (CPU only, untimed). Written independently of Burr's scripts from
 * the recipe in Burr's EI-5x handoff. Args: GGUF, source dir (DynamisGPU 0d7c7f5 blobs), tokens-4k.csv, tokens-32k.csv.
 * Prints every input and output digest, the ID counts, each ledger comparison and a negative control. Exit 0 only if
 * both ledgers match exactly and the negative control fails at its index.
 */
public class GateA {
    static final int SHORT_CODE_POINTS = 40_000, LEDGER_4K = 4224, EXTRA_PART = 28673;

    public static void main(String[] a) throws Exception {
        Path gguf = Path.of(a[0]), src = Path.of(a[1]);
        byte[] readme = Files.readAllBytes(src.resolve("README.md"));
        byte[] prim = Files.readAllBytes(src.resolve("docs_primitives.md"));
        byte[] comp = Files.readAllBytes(src.resolve("docs_compute-runtime.md"));
        byte[] road = Files.readAllBytes(src.resolve("docs_roadmap.md"));
        for (byte[] b : List.of(readme, prim, comp, road)) {
            if (!Arrays.equals(new String(b, StandardCharsets.UTF_8).getBytes(StandardCharsets.UTF_8), b))
                throw new IllegalStateException("a source blob is not valid UTF-8");
        }

        String joined = new String(readme, StandardCharsets.UTF_8) + "\n\n" + new String(prim, StandardCharsets.UTF_8);
        if (joined.codePointCount(0, joined.length()) < SHORT_CODE_POINTS) throw new IllegalStateException("short source too short");
        String shortText = joined.substring(0, joined.offsetByCodePoints(0, SHORT_CODE_POINTS));
        byte[] shortBytes = shortText.getBytes(StandardCharsets.UTF_8);

        var extra = new java.io.ByteArrayOutputStream();
        extra.writeBytes(prim); extra.writeBytes("\n\n".getBytes(StandardCharsets.US_ASCII));
        extra.writeBytes(comp); extra.writeBytes("\n\n".getBytes(StandardCharsets.US_ASCII));
        extra.writeBytes(road);
        byte[] extraBytes = extra.toByteArray();
        String extraText = new String(extraBytes, StandardCharsets.UTF_8);

        System.out.println("short source: " + shortBytes.length + " bytes, " + SHORT_CODE_POINTS + " code points, sha256 " + sha(shortBytes));
        System.out.println("extra source: " + extraBytes.length + " bytes, sha256 " + sha(extraBytes));

        // The 0.3.0 receipt's tokenizer digest (Gguf.tokenizerSha256 is package-private: reflection, read only).
        Class<?> ggufClass = Class.forName("org.dynamisengine.nn.inference.llama31metal.Gguf");
        Method open = ggufClass.getDeclaredMethod("open", Path.class); open.setAccessible(true);
        Method tokSha = ggufClass.getDeclaredMethod("tokenizerSha256"); tokSha.setAccessible(true);
        try (var file = (AutoCloseable) open.invoke(null, gguf)) {
            System.out.println("tokenizerDigest (0.3.0 receipt): " + HexFormat.of().formatHex((byte[]) tokSha.invoke(file)));
        }

        LlamaTokenizer tok = LlamaTokenizer.load(gguf);
        int[] shortIds = tok.encode(shortText, true, false);
        int[] extraIds = tok.encode(extraText, true, false);
        System.out.println("bos " + tok.bosTokenId() + "; shortIDs " + shortIds.length + " (first " + shortIds[0] + "); extraIDs "
                + extraIds.length + " (first " + extraIds[0] + ")");

        int[] l4 = Arrays.copyOfRange(shortIds, 0, LEDGER_4K);
        int[] l32 = new int[EXTRA_PART + LEDGER_4K - 1];
        System.arraycopy(extraIds, 0, l32, 0, EXTRA_PART);
        System.arraycopy(shortIds, 1, l32, EXTRA_PART, LEDGER_4K - 1);

        boolean ok = compare("4K", l4, csv(Path.of(a[2])), 4096) & compare("32K", l32, csv(Path.of(a[3])), 32768);

        // Negative control: one changed ID in a copy must fail at its index.
        int[] wrong = l32.clone(); int at = 32768 - 1; wrong[at] ^= 1;
        int first = mismatch(wrong, csv(Path.of(a[3])));
        boolean neg = first == at;
        System.out.println("negative control: changed ID at " + at + " -> first mismatch " + first + (neg ? " (fails as intended)" : " (NOT DETECTED)"));
        System.out.println(ok && neg ? "GATE A ON EI 0.3.0: PASS" : "GATE A ON EI 0.3.0: FAIL");
        System.exit(ok && neg ? 0 : 1);
    }

    static boolean compare(String name, int[] got, int[] ledger, int prefill) throws Exception {
        int m = mismatch(got, ledger);
        boolean ok = m < 0;
        System.out.println(name + ": reconstructed " + got.length + " IDs, ledger " + ledger.length + "; "
                + (ok ? "all IDs equal" : "FIRST MISMATCH at " + m) + "; prefill [0:" + prefill + ") "
                + (mismatch(Arrays.copyOf(got, Math.min(prefill, got.length)), Arrays.copyOf(ledger, Math.min(prefill, ledger.length))) < 0 ? "equal" : "DIFFERS")
                + ", teacher-forced [" + prefill + ":" + (prefill + 128) + ") "
                + (got.length == prefill + 128 && ledger.length == prefill + 128
                   && mismatch(Arrays.copyOfRange(got, prefill, prefill + 128), Arrays.copyOfRange(ledger, prefill, prefill + 128)) < 0 ? "equal" : "DIFFERS")
                + "; ID digest (int32 LE) " + idSha(got));
        return ok && got.length == prefill + 128;
    }

    static int mismatch(int[] x, int[] y) {
        int n = Math.min(x.length, y.length);
        for (int i = 0; i < n; i++) if (x[i] != y[i]) return i;
        return x.length == y.length ? -1 : n;
    }

    static int[] csv(Path p) throws Exception {
        var lines = Files.readAllLines(p, StandardCharsets.US_ASCII);
        if (!lines.get(0).equals("position,input_token")) throw new IllegalStateException("unexpected header in " + p);
        List<Integer> ids = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).isEmpty()) continue;
            String[] f = lines.get(i).split(",");
            if (Integer.parseInt(f[0]) != ids.size()) throw new IllegalStateException("position gap in " + p + " at line " + (i + 1));
            ids.add(Integer.parseInt(f[1]));
        }
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    static String sha(byte[] b) throws Exception { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b)); }

    static String idSha(int[] ids) throws Exception {
        var buf = ByteBuffer.allocate(ids.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int id : ids) buf.putInt(id);
        return sha(buf.array());
    }
}
