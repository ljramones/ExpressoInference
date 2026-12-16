package org.dynamisengine.nn.inference.llama31metal;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3·O, CPU only: the receipt's identities. The shader manifest digest equals the bits gates' manifest tool's
 * (the bits gates' manifest) on a fixture whose digest that tool computed; versions come from the class path's jars and
 * the engine's filtered resource; the model digest is the file's SHA-256; the tokenizer digest covers the tokenizer's
 * metadata entries and not the chat template.
 */
class ReceiptTest {
    private static final byte[] SPV = {3, 2, 0x23, 7, 0, 1, 2, 3};
    /** shader_manifest.py on the fixture jar below (3 entries: 1 .metal, 1 .spv, 1 .properties), 2026-12-14. */
    private static final String FIXTURE_MANIFEST = "c47b95d043e7a3dc3247443acd4cd4327279dc701ee185458ea9046c7150a20d";

    private static Map<String, byte[]> fixtureEntries() {
        var m = new LinkedHashMap<String, byte[]>();
        m.put("kernels/a.metal", "kernel void a() {}\n".getBytes(StandardCharsets.UTF_8));
        m.put("kernels/b.spv", SPV);
        m.put("kernels/routes.properties", "x=1\n".getBytes(StandardCharsets.UTF_8));
        m.put("META-INF/maven/g/a/pom.properties", "version=9\n".getBytes(StandardCharsets.UTF_8));   // META-INF: excluded
        m.put("org/x/Foo.class", new byte[] {(byte) 0xca, (byte) 0xfe, (byte) 0xba, (byte) 0xbe});      // not a shader resource
        m.put("kernels/readme.txt", "no".getBytes(StandardCharsets.UTF_8));
        return m;
    }

    @Test void theShaderManifestEqualsTheToolsDigestForAJarAndADirectory(@TempDir Path dir) throws Exception {
        Path jar = dir.resolve("fixture.jar");
        try (var out = new JarOutputStream(Files.newOutputStream(jar))) {
            out.putNextEntry(new JarEntry("kernels/"));
            out.closeEntry();
            for (var e : fixtureEntries().entrySet()) {
                out.putNextEntry(new JarEntry(e.getKey()));
                out.write(e.getValue());
                out.closeEntry();
            }
        }
        assertEquals(FIXTURE_MANIFEST, Identity.shaderManifest(jar));
        Path classes = dir.resolve("classes");
        for (var e : fixtureEntries().entrySet()) {
            Path f = classes.resolve(e.getKey());
            Files.createDirectories(f.getParent());
            Files.write(f, e.getValue());
        }
        assertEquals(FIXTURE_MANIFEST, Identity.shaderManifest(classes));
        Files.write(classes.resolve("kernels/a.metal"), "kernel void b() {}\n".getBytes(StandardCharsets.UTF_8));
        assertNotEquals(FIXTURE_MANIFEST, Identity.shaderManifest(classes), "a shader change changes the digest");
    }

    @Test void versionsComeFromTheClassPathAndTheFilteredResource() {
        assertNotEquals(Identity.UNKNOWN, Identity.engineVersion(), "expresso-inference.properties is filtered by the build");
        assertFalse(Identity.engineVersion().contains("${"));
        assertTrue(Identity.kernelLibraryVersion().matches("\\d+\\.\\d+\\.\\d+.*"), Identity.kernelLibraryVersion());
        assertTrue(Identity.gpuRuntimeVersion().matches("\\d+\\.\\d+\\.\\d+.*"), Identity.gpuRuntimeVersion());
        assertTrue(Identity.shaderManifestDigest().matches("[0-9a-f]{64}"), "the kernel jar's shader manifest");
        System.out.printf("receipt identities: engine %s, DynamisMLKernels %s (shader manifest %s), DynamisGPU %s, OS build %s%n",
                Identity.engineVersion(), Identity.kernelLibraryVersion(), Identity.shaderManifestDigest(), Identity.gpuRuntimeVersion(),
                Identity.osBuild());
    }

    @Test void theOsBuildIsReadFromSystemVersionPlist(@TempDir Path dir) throws Exception {
        String plist = """
                <?xml version="1.0" encoding="UTF-8"?>
                <plist version="1.0"><dict>
                \t<key>ProductBuildVersion</key>
                \t<string>25A123b</string>
                \t<key>ProductVersion</key>
                \t<string>26.0</string>
                </dict></plist>
                """;
        assertEquals("25A123b", Identity.parseBuild(plist));
        assertEquals(Identity.UNKNOWN, Identity.parseBuild("<plist/>"));
        Path file = dir.resolve("SystemVersion.plist");
        Files.writeString(file, plist);
        assertEquals("25A123b", Identity.osBuild(file));
        assertEquals(Identity.UNKNOWN, Identity.osBuild(dir.resolve("absent.plist")));
    }

    @Test void flagsAreTheKernelAndRouteProperties() {
        var p = new Properties();
        p.setProperty("expresso.foldRopeKv", "true");
        p.setProperty("dynamismlkernels.upgate.variant", "g1c");
        p.setProperty("dynamisgpu.reproducible", "false");
        p.setProperty("user.home", "/elsewhere");
        p.setProperty("java.version", "25");
        p.setProperty("expressoX", "no");
        assertEquals(List.of("dynamisgpu.reproducible", "dynamismlkernels.upgate.variant", "expresso.foldRopeKv"),
                List.copyOf(Identity.flags(p).keySet()));
    }

    @Test void tokenDigestsAreSha256OfLittleEndianInt32() throws Exception {
        int[] ids = {128000, 1, -1, 70000};
        var b = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        for (int id : ids) b.putInt(id);
        assertEquals(HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b.array())), Identity.sha256(ids));
        assertEquals("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", Identity.sha256(new int[0]));
    }

    private static Receipt receipt(int[] stops) {
        var sampling = new Receipt.Sampling(0.7, 42, 0.7f, 0, 1f, 42, stops, null);
        var execution = new Receipt.Execution(4352, 512, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION, true,
                Map.of("attention.decode", "c24"), Map.of("expresso.foldRopeKv", "true"), "Apple M4 Max", "Mac OS X 26.0 aarch64",
                "25A123b", "25");
        var request = new Receipt.Request(0, 4096, "aa", 128, 128, "bb", LlamaModel.FinishReason.LENGTH);
        return new Receipt("0.2.0", "v2", LlamaModel.NumericMode.DEFAULT, "0.2.1", "cc", "2.1.0", "dd", "ee",
                "0.1.0", "burr.llama31-bpe.v1", "ff", null,
                sampling, execution, request);
    }

    @Test void aReceiptIsImmutableAndPrintsSortedKeyValueLines() {
        int[] stops = {128001, 7};
        var r = receipt(stops);
        stops[0] = 5;
        assertArrayEquals(new int[] {128001, 7}, r.sampling().extraStops(), "defensive copy in");
        r.sampling().extraStops()[0] = 6;
        assertArrayEquals(new int[] {128001, 7}, r.sampling().extraStops(), "defensive copy out");
        assertEquals(receipt(new int[] {128001, 7}), r, "value equality, arrays included");
        assertThrows(UnsupportedOperationException.class, () -> r.execution().flags().put("x", "y"));
        var lines = r.toText().lines().toList();
        assertEquals(lines.stream().sorted().toList(), lines, "sorted");
        assertTrue(lines.contains("kernels.shaderManifest=cc"));
        assertTrue(lines.contains("execution.flag.expresso.foldRopeKv=true"));
        assertTrue(lines.contains("execution.route.attention.decode=c24"));
        assertTrue(lines.contains("chatTemplate.sha256=null"), "no template is applied before Phase 5b-2");
        assertTrue(lines.contains("tokenizer.sha256=ee"), "the 0.3.0 key keeps its meaning");
        assertTrue(lines.contains("tokenizer.library.version=0.1.0"));
        assertTrue(lines.contains("tokenizer.definition.schema=burr.llama31-bpe.v1"));
        assertTrue(lines.contains("tokenizer.definition.sha256=ff"));
        assertTrue(lines.contains("request.finishReason=LENGTH"));
    }

    // ---------------------------------------------------------------- a minimal GGUF v3 file

    private static final class GgufWriter {
        final ByteArrayOutputStream out = new ByteArrayOutputStream();
        final Map<String, long[]> entries = new LinkedHashMap<>();

        void u32(int v) { var b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v); out.writeBytes(b.array()); }
        void u64(long v) { var b = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v); out.writeBytes(b.array()); }
        void str(String s) { byte[] b = s.getBytes(StandardCharsets.UTF_8); u64(b.length); out.writeBytes(b); }

        void kvString(String key, String value) {
            long start = out.size();
            str(key); u32(8); str(value);
            entries.put(key, new long[] {start, out.size()});
        }

        void kvStrings(String key, String... values) {
            long start = out.size();
            str(key); u32(9); u32(8); u64(values.length);
            for (String v : values) str(v);
            entries.put(key, new long[] {start, out.size()});
        }
    }

    private record Built(byte[] bytes, Map<String, long[]> entries) {
        /** The raw bytes of the named metadata entries, concatenated. */
        byte[] raw(String... keys) {
            var out = new ByteArrayOutputStream();
            for (String k : keys) out.write(bytes, (int) entries.get(k)[0], (int) (entries.get(k)[1] - entries.get(k)[0]));
            return out.toByteArray();
        }
    }

    /** Two F32 vectors of 4: token_embd.weight (not counted as weight bytes) and output_norm.weight. */
    private static Built gguf(String template, String... tokens) {
        var w = new GgufWriter();
        w.u32(0x46554747);
        w.u32(3);
        w.u64(2);   // tensors
        w.u64(4);   // metadata entries
        w.kvString("general.architecture", "llama");
        w.kvString("tokenizer.ggml.model", "gpt2");
        w.kvStrings("tokenizer.ggml.tokens", tokens);
        w.kvString("tokenizer.chat_template", template);
        for (var t : new String[] {"token_embd.weight", "output_norm.weight"}) {
            w.str(t); w.u32(1); w.u64(4); w.u32(0); w.u64(t.startsWith("token") ? 0 : 32);
        }
        while (w.out.size() % 32 != 0) w.out.write(0);
        w.out.writeBytes(new byte[64]);
        return new Built(w.out.toByteArray(), w.entries);
    }

    private static String sha(byte[] b) throws Exception { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b)); }

    @Test void modelAndTokenizerDigestsAndWeightBytes(@TempDir Path dir) throws Exception {
        var built = gguf("{{ messages }}", "a", "b", "<|eot_id|>");
        Path file = dir.resolve("m.gguf");
        Files.write(file, built.bytes());
        String tokenizer;
        try (var g = Gguf.open(file)) {
            assertEquals(sha(built.bytes()), HexFormat.of().formatHex(g.sha256()), "the model digest is the file's SHA-256");
            tokenizer = HexFormat.of().formatHex(g.tokenizerSha256());
            assertEquals(sha(built.raw("tokenizer.ggml.model", "tokenizer.ggml.tokens")), tokenizer,
                    "the raw tokenizer.* entries but the template, in file order");
            assertEquals(16, g.weightBytes(), "every tensor but the gathered embedding");
        }
        Path other = dir.resolve("template.gguf");
        var template = gguf("{{ something else }}", "a", "b", "<|eot_id|>");
        Files.write(other, template.bytes());
        try (var g = Gguf.open(other)) {
            assertEquals(tokenizer, HexFormat.of().formatHex(g.tokenizerSha256()), "the chat template is not part of the tokenizer");
            assertNotEquals(sha(built.bytes()), HexFormat.of().formatHex(g.sha256()));
        }
        Path vocab = dir.resolve("vocab.gguf");
        Files.write(vocab, gguf("{{ messages }}", "a", "c", "<|eot_id|>").bytes());
        try (var g = Gguf.open(vocab)) {
            assertNotEquals(tokenizer, HexFormat.of().formatHex(g.tokenizerSha256()), "a vocabulary change changes it");
        }
    }
}
