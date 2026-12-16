package org.dynamisengine.nn.inference.llama31metal;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.dynamisengine.burr.Tokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

/** Phase 5x: the Burr adapter's pin check and its handling of definitions Burr refuses (no checkpoint, no GPU). */
class TokenizerAdapterTest {
    @Test void theBuildPinsTheBurrLibraryOnTheClassPath() {
        String pin = Identity.tokenizerLibraryPin();
        assertNotEquals(Identity.UNKNOWN, pin, "expresso-inference.properties is filtered by the build");
        assertEquals(pin, Tokenizer.libraryVersion().orElse(null), "the packaged Burr jar reports the pinned version");
    }

    @Test void aWrongOrMissingLibraryVersionIsRefused() {
        LlamaTokenizer.requireLibrary("0.1.0", "0.1.0");
        var wrong = assertThrows(IllegalStateException.class, () -> LlamaTokenizer.requireLibrary("0.1.1", "0.1.0"));
        assertEquals("Burr tokenizer library 0.1.1 is loaded; the engine pins 0.1.0", wrong.getMessage());
        var missing = assertThrows(IllegalStateException.class, () -> LlamaTokenizer.requireLibrary(null, "0.1.0"));
        assertTrue(missing.getMessage().startsWith("The Burr tokenizer library reports no version"), missing.getMessage());
        LlamaTokenizer.requireLibrary(null, Identity.UNKNOWN);   // a build outside Maven has no pin
    }

    @Test void anIncompatibleDefinitionIsRefusedByBurr(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("small.gguf");
        Files.write(file, gguf(null));   // the supported profile and flags, but a 3-token vocabulary
        var e = assertThrows(IllegalArgumentException.class, () -> LlamaTokenizer.load(file));
        assertTrue(e.getMessage().startsWith("Burr rejected the tokenizer definition: "), e.getMessage());
    }

    @Test void anUnsupportedFlagIsRefusedByTheEngineFirst(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("flag.gguf");
        Files.write(file, gguf("tokenizer.ggml.add_eos_token"));
        var e = assertThrows(IllegalArgumentException.class, () -> LlamaTokenizer.load(file));
        assertEquals("Unsupported tokenizer normalization or special-token flags", e.getMessage());
    }

    /** A minimal GGUF v3 with the gpt2/llama-bpe profile, 3 tokens and one merge; {@code trueFlag} set to true if given. */
    private static byte[] gguf(String trueFlag) {
        var w = new W();
        w.u32(0x46554747); w.u32(3); w.u64(1); w.u64(trueFlag == null ? 8 : 9);
        w.str("general.architecture"); w.u32(8); w.str("llama");
        w.str("tokenizer.ggml.model"); w.u32(8); w.str("gpt2");
        w.str("tokenizer.ggml.pre"); w.u32(8); w.str("llama-bpe");
        w.str("tokenizer.ggml.tokens"); w.u32(9); w.u32(8); w.u64(3); w.str("a"); w.str("b"); w.str("ab");
        w.str("tokenizer.ggml.token_type"); w.u32(9); w.u32(5); w.u64(3); w.u32(1); w.u32(1); w.u32(1);
        w.str("tokenizer.ggml.merges"); w.u32(9); w.u32(8); w.u64(1); w.str("a b");
        w.str("tokenizer.ggml.bos_token_id"); w.u32(4); w.u32(0);
        w.str("tokenizer.ggml.eos_token_id"); w.u32(4); w.u32(1);
        if (trueFlag != null) { w.str(trueFlag); w.u32(7); w.out.write(1); }
        w.str("token_embd.weight"); w.u32(1); w.u64(4); w.u32(0); w.u64(0);
        while (w.out.size() % 32 != 0) w.out.write(0);
        w.out.writeBytes(new byte[32]);
        return w.out.toByteArray();
    }

    private static final class W {
        final ByteArrayOutputStream out = new ByteArrayOutputStream();
        void u32(int v) { out.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array()); }
        void u64(long v) { out.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array()); }
        void str(String s) { byte[] b = s.getBytes(StandardCharsets.UTF_8); u64(b.length); out.writeBytes(b); }
    }
}
