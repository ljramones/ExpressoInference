package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

/** Phase 5x, Gate A's prefill-boundary assertion (no checkpoint, no GPU). */
class LedgerCheckTest {
    @Test void equalIdsPassAndReturnThePrompt() {
        int[] ledger = {128000, 5, 6, 7, 8, 9};
        assertArrayEquals(new int[] {128000, 5, 6, 7}, LedgerCheck.require(ledger.clone(), ledger, 4, 2));
    }

    @Test void aWrongPromptIdFailsAtItsIndex() {
        int[] ledger = {128000, 5, 6, 7, 8, 9};
        int[] ids = ledger.clone(); ids[3] = 70;
        var e = assertThrows(IllegalStateException.class, () -> LedgerCheck.require(ids, ledger, 4, 2));
        assertTrue(e.getMessage().startsWith("Prompt ID 3 is 70, the ledger has 7"), e.getMessage());
    }

    @Test void aWrongTeacherForcedIdFailsAtItsIndex() {
        int[] ledger = {128000, 5, 6, 7, 8, 9};
        int[] ids = ledger.clone(); ids[5] = 1;
        var e = assertThrows(IllegalStateException.class, () -> LedgerCheck.require(ids, ledger, 4, 2));
        assertTrue(e.getMessage().startsWith("Teacher-forced ID 5 is 1"), e.getMessage());
    }

    @Test void lengthsMustBePrefillPlusForced() {
        int[] ledger = {128000, 5, 6, 7, 8, 9};
        assertThrows(IllegalStateException.class, () -> LedgerCheck.require(new int[] {128000, 5, 6, 7, 8}, ledger, 4, 2));
        assertThrows(IllegalStateException.class, () -> LedgerCheck.require(ledger, ledger, 4, 1));
    }

    @Test void theLedgerFormatIsCheckedOnRead(@TempDir Path dir) throws Exception {
        Path ok = dir.resolve("ok.csv"), gap = dir.resolve("gap.csv");
        Files.writeString(ok, "position,input_token\n0,128000\n1,2\n");
        Files.writeString(gap, "position,input_token\n0,128000\n2,2\n");
        assertArrayEquals(new int[] {128000, 2}, LedgerCheck.read(ok));
        assertThrows(IllegalArgumentException.class, () -> LedgerCheck.read(gap));
    }
}
