package org.dynamisengine.nn.inference.llama31metal;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HexFormat;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 5x on the real checkpoint, CPU only (the GGUF reader and the tokenizer; no model, no GPU): the receipt's tokenizer
 * identity fixture agreed with Burr, and Gate A through the adapter. Gate A also needs
 * {@code -Dexpresso.gateA.sources=DIR} holding DynamisGPU {@code 0d7c7f56d110a87d6f38ae1d2201b4c1f2b0800b}'s README.md,
 * docs/primitives.md, docs/compute-runtime.md and docs/roadmap.md, saved as README.md, docs_primitives.md,
 * docs_compute-runtime.md and docs_roadmap.md.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class BurrAdapterCheckpointTest {
    /** Agreed with Burr (EI-5x handoff): the 0.3.0 digest, unchanged, and the checkpoint's Burr definition identity. */
    static final String TOKENIZER_SHA256 = "e7d3803fd25fa8be6864f6407213a6769df77c3811dca9731b57ee2efb0104e5";
    static final String DEFINITION_SCHEMA = "burr.llama31-bpe.v1";
    static final String DEFINITION_SHA256 = "18dce9a168352b6fb4fbcd86a0a0355b68b3488f16db6a889e3c70370594d3e3";
    /** Burr's qualification/scalar/identity-vector.json: the checkpoint's identity and one of its altered variants. */
    static final String DEFINITION_ID = DEFINITION_SCHEMA + ":" + DEFINITION_SHA256;
    static final String SWAPPED_IDS_VARIANT = "burr.llama31-bpe.v1:c10bc1f051a3fccd02d57f5ef35400e3b15f915678a2378094a18ca7d6fd7f74";
    /** The Burr release the engine is qualified with. */
    static final String LIBRARY_VERSION = "0.1.0";

    @Test void theReceiptIdentityFixture() throws Exception {
        try (var file = Gguf.open(Path.of(System.getProperty("nnjava.test.gguf")))) {
            assertEquals(TOKENIZER_SHA256, HexFormat.of().formatHex(file.tokenizerSha256()), "tokenizer.sha256 keeps its 0.3.0 value");
            var tokenizer = LlamaTokenizer.from(file);
            assertEquals(DEFINITION_SCHEMA, tokenizer.definitionSchema());
            assertEquals(DEFINITION_SHA256, tokenizer.definitionDigest());
            assertTrue(tokenizer.definitionDigest().matches("[0-9a-f]{64}"));
            assertEquals(Identity.tokenizerLibraryPin(), tokenizer.libraryVersion(), "the loaded Burr is the pinned one");
            assertEquals(LIBRARY_VERSION, tokenizer.libraryVersion());
            System.out.printf("5x receipt fixture: tokenizer.sha256 %s, tokenizer.library.version %s, %s:%s%n", TOKENIZER_SHA256,
                    tokenizer.libraryVersion(), tokenizer.definitionSchema(), tokenizer.definitionDigest());
        }
    }

    /** Gate D: a supported definition with the expected identity loads; the same definition with a wrong one does not. */
    @Test void theDefinitionIdentityPin() throws Exception {
        try (var file = Gguf.open(Path.of(System.getProperty("nnjava.test.gguf")))) {
            var pinned = LlamaTokenizer.from(file, DEFINITION_ID);
            assertEquals(DEFINITION_ID, pinned.definitionId());
            var e = assertThrows(IllegalArgumentException.class, () -> LlamaTokenizer.from(file, SWAPPED_IDS_VARIANT));
            assertTrue(e.getMessage().startsWith("The tokenizer definition is not the expected " + SWAPPED_IDS_VARIANT + ": "), e.getMessage());
            assertEquals(org.dynamisengine.burr.TokenizerFailure.Code.IDENTITY_MISMATCH,
                    ((org.dynamisengine.burr.TokenizerFailure) e.getCause()).code());
            System.out.printf("5x Gate D: %s accepted; the wrong expected identity %s refused (IDENTITY_MISMATCH)%n",
                    DEFINITION_ID, SWAPPED_IDS_VARIANT);
        }
    }

    @Test @EnabledIfSystemProperty(named = "expresso.gateA.sources", matches = ".+")
    void gateAThroughTheAdapter() throws Exception {
        Path src = Path.of(System.getProperty("expresso.gateA.sources"));
        byte[] readme = Files.readAllBytes(src.resolve("README.md")), prim = Files.readAllBytes(src.resolve("docs_primitives.md"));
        byte[] comp = Files.readAllBytes(src.resolve("docs_compute-runtime.md")), road = Files.readAllBytes(src.resolve("docs_roadmap.md"));
        String joined = new String(readme, StandardCharsets.UTF_8) + "\n\n" + new String(prim, StandardCharsets.UTF_8);
        String shortText = joined.substring(0, joined.offsetByCodePoints(0, 40_000));
        var extra = new java.io.ByteArrayOutputStream();
        extra.writeBytes(prim); extra.writeBytes(new byte[] {'\n', '\n'}); extra.writeBytes(comp);
        extra.writeBytes(new byte[] {'\n', '\n'}); extra.writeBytes(road);
        assertEquals("7c6177d28349afc815a58635c8021d8fe1766efb1ec1efc4423dddafdece0cf5", sha(shortText.getBytes(StandardCharsets.UTF_8)));
        assertEquals("39ceadf10c72c5f598d6d9f39c6e99a5b07bc0e48911834cc43d3ac9a6a2f2ce", sha(extra.toByteArray()));

        var tokenizer = LlamaTokenizer.load(Path.of(System.getProperty("nnjava.test.gguf")));
        int[] shortIds = tokenizer.encode(shortText, true, false);
        int[] extraIds = tokenizer.encode(new String(extra.toByteArray(), StandardCharsets.UTF_8), true, false);
        int[] ids4k = Arrays.copyOf(shortIds, 4224);
        int[] ids32k = new int[32896];
        System.arraycopy(extraIds, 0, ids32k, 0, 28673);
        System.arraycopy(shortIds, 1, ids32k, 28673, 4223);

        int[] ledger4k = LedgerCheck.read(Path.of("bench/fixtures/tokens-4k.csv"));
        int[] ledger32k = LedgerCheck.read(Path.of("bench/fixtures/tokens-32k.csv"));
        assertEquals(4096, LedgerCheck.require(ids4k, ledger4k, 4096, 128).length);
        assertEquals(32768, LedgerCheck.require(ids32k, ledger32k, 32768, 128).length);
        int[] wrong = ids32k.clone();
        wrong[32767] ^= 1;
        var e = assertThrows(IllegalStateException.class, () -> LedgerCheck.require(wrong, ledger32k, 32768, 128));
        assertTrue(e.getMessage().startsWith("Prompt ID 32767 "), e.getMessage());
        System.out.printf("5x Gate A through the adapter: 4K %d/%d and 32K %d/%d IDs equal; a wrong ID at 32767 is refused%n",
                ids4k.length, ledger4k.length, ids32k.length, ledger32k.length);
    }

    private static String sha(byte[] b) throws Exception {
        return HexFormat.of().formatHex(java.security.MessageDigest.getInstance("SHA-256").digest(b));
    }
}
