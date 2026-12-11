package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Path;
import java.util.ArrayList;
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
        try (var model = LlamaModel.open(file, 1024, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
             var prefix = model.session()) {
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
            var branches = new ArrayList<LlamaModel.Session>();
            var tickets = new ArrayList<LlamaModel.PendingQuestion>();
            var expected = new ArrayList<float[]>();
            try {
                for (int user = 0; user < 4; user++) {
                    int[] question = new int[129];
                    for (int i = 0; i < question.length; i++) question[i] = 90 + user * 83 + i;
                    var policy = user % 2 == 0 ? LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION : precision;
                    try (var ref = prefix.fork(policy)) {
                        expected.add(ref.prefill(question));
                    }
                    var branch = prefix.fork(policy);
                    branches.add(branch);
                    tickets.add(branch.question(question));
                    Arrays.fill(question, -1);
                }
                model.ingestQuestions(tickets);
                for (int i = 0; i < tickets.size(); i++) {
                    assertQualified(expected.get(i), tickets.get(i).finish());
                    assertEquals(190, branches.get(i).position());
                }
            } finally {
                tickets.forEach(LlamaModel.PendingQuestion::close);
                branches.forEach(LlamaModel.Session::close);
            }
        }
    }

    // Frozen real-checkpoint qualification used by the public serving and advancing-decode experiments.
    private static void assertQualified(float[] ref, float[] actual) {
        assertEquals(ref.length, actual.length);
        int topRef = 0, topActual = 0;
        for (int i = 0; i < ref.length; i++) {
            assertTrue(Float.isFinite(ref[i]) && Float.isFinite(actual[i]));
            if (ref[i] > ref[topRef]) topRef = i;
            if (actual[i] > actual[topActual]) topActual = i;
        }
        double rss = 0, maxAbs = 0, zRef = 0, zActual = 0, diff = 0;
        int refRank = 1, actualRank = 1;
        for (int i = 0; i < ref.length; i++) {
            double delta = (double) ref[i] - actual[i];
            maxAbs = Math.max(maxAbs, Math.abs(delta));
            rss += delta * delta;
            double x = (double) ref[i] - ref[topRef];
            double y = (double) actual[i] - actual[topActual];
            double e = Math.exp(x);
            zRef += e;
            zActual += Math.exp(y);
            diff += e * (x - y);
            if (ref[i] > ref[topActual]) actualRank++;
            if (actual[i] > actual[topRef]) refRank++;
        }
        double kl = diff / zRef + Math.log(zActual / zRef);
        assertTrue(maxAbs <= 1.0 && Math.sqrt(rss / ref.length) <= 0.15 && kl <= 0.01
                && actualRank <= 5 && refRank <= 5,
                "Full-logit gate failed: max=" + maxAbs + " KL=" + kl + " ranks=" + actualRank + "," + refRank);
    }
}
