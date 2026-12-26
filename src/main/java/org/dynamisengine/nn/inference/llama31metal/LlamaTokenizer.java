package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import org.dynamisengine.burr.EncodeOptions;
import org.dynamisengine.burr.Tokenizer;
import org.dynamisengine.burr.TokenizerDefinition;
import org.dynamisengine.burr.TokenizerFailure;

/**
 * GGUF byte-level BPE for the Llama 3.1 gpt2/llama-bpe vocabulary (Phase 5x: delegates to Burr).
 * <p>
 * The engine validates the GGUF tokenizer metadata (profile, flags, BOS and EOS), builds Burr's definition from it and
 * delegates every encode and decode to Burr's {@link Tokenizer}. There is one tokenization algorithm, Burr's. The public
 * methods are unchanged from 0.3.0. Instances own their vocabulary and can be reused after the checkpoint file is closed.
 */
public final class LlamaTokenizer {
    /** The GGUF tokenizer flags the engine supports, with their only accepted values (absent flags take these). */
    static final Map<String, Boolean> FLAGS = flags();

    private final Tokenizer burr;

    private LlamaTokenizer(Tokenizer burr) { this.burr = burr; }

    public static LlamaTokenizer load(Path gguf) throws IOException {
        try (var file = Gguf.open(gguf)) { return from(file); }
    }

    static LlamaTokenizer from(Gguf file) { return from(file, null); }

    /**
     * Phase 5x, Gate D: {@code expectedDefinitionId} (schema-qualified, {@code burr.llama31-bpe.v1:<64 hex>}) is a
     * deployment pin. Burr refuses a definition with any other identity before a tokenizer exists. {@code null}: no pin.
     */
    static LlamaTokenizer from(Gguf file, String expectedDefinitionId) {
        if (!"gpt2".equals(file.text("tokenizer.ggml.model")) || !"llama-bpe".equals(file.text("tokenizer.ggml.pre"))) {
            throw new IllegalArgumentException("Expected a GGUF gpt2/llama-bpe tokenizer");
        }
        var effective = new LinkedHashMap<String, Boolean>();
        for (var f : FLAGS.entrySet()) {
            boolean value = file.flag("tokenizer.ggml." + f.getKey(), f.getValue());
            if (value != f.getValue()) throw new IllegalArgumentException("Unsupported tokenizer normalization or special-token flags");
            effective.put(f.getKey(), value);
        }
        requireLibrary(Tokenizer.libraryVersion().orElse(null), Identity.tokenizerLibraryPin());
        // GGUF reads first, so a missing or mistyped entry is reported as the engine's error, not Burr's.
        String model = file.text("tokenizer.ggml.model"), pre = file.text("tokenizer.ggml.pre");
        String[] vocabulary = file.strings("tokenizer.ggml.tokens"), merges = file.strings("tokenizer.ggml.merges");
        int[] types = file.integers("tokenizer.ggml.token_type");
        int bos = file.integer("tokenizer.ggml.bos_token_id"), eos = file.integer("tokenizer.ggml.eos_token_id");
        try {
            // Burr validates in the constructor as well as in prepare: both are inside the try.
            var definition = new TokenizerDefinition(model, pre, effective, vocabulary, types, merges, bos, eos);
            return new LlamaTokenizer(expectedDefinitionId == null ? Tokenizer.prepare(definition)
                    : Tokenizer.prepare(definition, expectedDefinitionId));
        } catch (IllegalArgumentException e) {
            if (e instanceof TokenizerFailure f && f.code() == TokenizerFailure.Code.IDENTITY_MISMATCH) {
                throw new IllegalArgumentException("The tokenizer definition is not the expected " + expectedDefinitionId + ": " + e.getMessage(), e);
            }
            throw new IllegalArgumentException("Burr rejected the tokenizer definition: " + e.getMessage(), e);
        }
    }

    /**
     * Phase 5x pin check, fail closed: the loaded Burr library must be the version the engine was built against. A build
     * outside Maven has no pin ({@link Identity#UNKNOWN}) and is not checked; a packaged engine with a library that
     * reports no version is refused.
     */
    static void requireLibrary(String loaded, String pinned) {
        if (Identity.UNKNOWN.equals(pinned)) return;
        if (loaded == null) throw new IllegalStateException("The Burr tokenizer library reports no version; the engine pins " + pinned);
        if (!loaded.equals(pinned)) throw new IllegalStateException("Burr tokenizer library " + loaded + " is loaded; the engine pins " + pinned);
    }

    public int bosTokenId() { return burr.bosTokenId(); }
    public int eosTokenId() { return burr.eosTokenId(); }
    public int vocabularySize() { return burr.vocabularySize(); }
    public boolean isEndOfGeneration(int token) { return burr.isEndOfGeneration(token); }

    /** Encode Unicode scalar text. A requested BOS is prepended even if the text starts with a literal BOS. */
    public int[] encode(String text, boolean addBos, boolean parseSpecial) {
        return burr.encode(Objects.requireNonNull(text), new EncodeOptions(addBos, parseSpecial));
    }

    /** Raw bytes for a vocabulary item. A token may contain just part of a UTF-8 code point. */
    public byte[] tokenBytes(int token, boolean renderSpecial) { return burr.tokenBytes(token, renderSpecial); }

    /** Decode with the checkpoint's native punctuation/contraction cleanup. Incomplete UTF-8 is replaced with U+FFFD. Use tokenBytes for verbatim output. */
    public String decode(int[] ids, boolean renderSpecial) { return burr.decode(ids, renderSpecial); }

    /** Receipt: the Burr library version actually loaded ({@link Identity#UNKNOWN} if it reports none). */
    String libraryVersion() { return Tokenizer.libraryVersion().orElse(Identity.UNKNOWN); }
    /** Receipt: the schema of Burr's definition identity. */
    String definitionSchema() { return TokenizerDefinition.SCHEMA; }
    /** Receipt: SHA-256 of the effective definition, 64 lowercase hex digits. */
    String definitionDigest() { return burr.definitionDigest(); }
    /** Gate D: the schema-qualified identity, {@code <schema>:<digest>}. */
    String definitionId() { return burr.definitionId(); }

    private static Map<String, Boolean> flags() {
        var m = new LinkedHashMap<String, Boolean>();
        m.put("add_bos_token", true);
        m.put("clean_spaces", true);
        m.put("add_eos_token", false);
        m.put("add_sep_token", false);
        m.put("add_space_prefix", false);
        m.put("remove_extra_whitespaces", false);
        m.put("normalizer.nfc", false);
        m.put("normalizer.lowercase", false);
        m.put("normalizer.strip_accents", false);
        return java.util.Collections.unmodifiableMap(m);
    }
}
