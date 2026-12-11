package org.dynamisengine.nn.inference.llama31metal;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** Decision D7 (Larry, 2026-12-11): FP16 reconstruction is the default; the 0.1.0 name is a deprecated alias of it. */
class PrefillPrecisionTest {
    @SuppressWarnings("deprecation")
    @Test void theDeprecatedNameIsAnAliasOfReconstruction() {
        assertTrue(LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION.reconstructs());
        assertTrue(LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512.reconstructs());
        assertFalse(LlamaModel.PrefillPrecision.PACKED.reconstructs());
    }
}
