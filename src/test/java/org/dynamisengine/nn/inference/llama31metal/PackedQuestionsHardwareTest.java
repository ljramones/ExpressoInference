package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class PackedQuestionsHardwareTest {
    @Test void cancellingAnIngestedQuestionLeavesItsPartialPageAndSiblingUsable() throws Exception {
        var file = Path.of(System.getProperty("nnjava.test.gguf"));
        var precision = LlamaModel.PrefillPrecision.PACKED;
        try (var model = LlamaModel.open(file, 512); var prefix = model.session()) {
            int[] common = new int[61];
            Arrays.fill(common, 45);
            prefix.append(common);
            try (var a = prefix.fork(precision); var b = prefix.fork(precision);
                    var reference = prefix.fork(precision);
                    var first = a.question(new int[]{22, 32, 47, 51, 62});
                    var second = b.question(new int[]{37, 26, 41, 72, 11})) {
                assertThrows(IllegalArgumentException.class, () -> model.ingestQuestions(List.of(first, first)));
                model.ingestQuestions(List.of(first, second));
                second.close();
                assertEquals(61, b.position());
                assertArrayEquals(reference.decode(88), b.decode(88));
                assertThrows(IllegalStateException.class, second::finish);
                assertEquals(model.vocabularySize(), first.finish().length);
                assertEquals(66, a.position());
                assertEquals(61, prefix.position());
                try (var single = b.question(new int[]{99})) {
                    model.ingestQuestions(List.of(single));
                    assertArrayEquals(reference.decode(99), single.finish());
                }
            }
        }
    }
}
