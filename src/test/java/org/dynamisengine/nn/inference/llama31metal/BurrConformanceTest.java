package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import org.dynamisengine.burr.conformance.ConformanceSuite;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Phase 5x, Gate B: Burr's released conformance suite (llama.cpp b12977 expectations, frozen by Burr) replayed through the
 * engine's public tokenizer facade on the qualified checkpoint. CPU only: the GGUF reader and the tokenizer.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class BurrConformanceTest {
    @Test void theReleasedSuitePassesThroughTheEngineFacade() throws Exception {
        var tokenizer = LlamaTokenizer.load(Path.of(System.getProperty("nnjava.test.gguf")));
        var result = ConformanceSuite.verify(new ConformanceSuite.Subject() {
            @Override public int[] encode(String text, boolean addBos, boolean parseSpecial) { return tokenizer.encode(text, addBos, parseSpecial); }
            @Override public String decode(int[] ids, boolean renderSpecial) { return tokenizer.decode(ids, renderSpecial); }
            @Override public byte[] tokenBytes(int token, boolean renderSpecial) { return tokenizer.tokenBytes(token, renderSpecial); }
            @Override public int vocabularySize() { return tokenizer.vocabularySize(); }
            @Override public boolean isEndOfGeneration(int token) { return tokenizer.isEndOfGeneration(token); }
        });
        assertEquals(2660, result.encodes());
        assertEquals(5320, result.decodes());
        assertEquals(128256, result.piecesPerMode());
        System.out.printf("5x Gate B: Burr conformance suite through the engine facade: %d encodes, %d decodes, %d pieces per mode%n",
                result.encodes(), result.decodes(), result.piecesPerMode());
    }
}
