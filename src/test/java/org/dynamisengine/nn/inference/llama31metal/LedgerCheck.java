package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Phase 5x, Gate A: the prompt IDs that reach the engine's prefill must equal the frozen token ledger
 * ({@code bench/fixtures/tokens-*.csv}). A driver calls {@link #require} on the IDs its text path produced, before it
 * opens the model: a wrong ID fails here, at its index, before any execution.
 */
final class LedgerCheck {
    private LedgerCheck() {}

    /** The ledger's IDs, in position order ({@code position,input_token}; positions must run 0, 1, 2, …). */
    static int[] read(Path csv) throws IOException {
        var lines = Files.readAllLines(csv, StandardCharsets.US_ASCII);
        if (lines.isEmpty() || !lines.get(0).equals("position,input_token")) throw new IllegalArgumentException("Not a token ledger: " + csv);
        int[] ids = new int[lines.size() - 1];
        int n = 0;
        for (String line : lines.subList(1, lines.size())) {
            if (line.isEmpty()) continue;
            int comma = line.indexOf(',');
            if (comma < 0 || Integer.parseInt(line.substring(0, comma)) != n) throw new IllegalArgumentException("Position gap in " + csv + " at row " + n);
            ids[n++] = Integer.parseInt(line.substring(comma + 1));
        }
        return Arrays.copyOf(ids, n);
    }

    /**
     * Checks {@code ids} against {@code ledger}: the prompt {@code [0, prefill)} that reaches prefill, then the
     * {@code forced} teacher-forced IDs after it. Both arrays must hold exactly {@code prefill + forced} IDs. Returns the
     * verified prompt. Throws at the first differing index.
     */
    static int[] require(int[] ids, int[] ledger, int prefill, int forced) {
        int n = prefill + forced;
        if (ledger.length != n) throw new IllegalStateException("The ledger holds " + ledger.length + " IDs, expected " + n);
        if (ids.length != n) throw new IllegalStateException("The text path produced " + ids.length + " IDs, expected " + n);
        int at = Arrays.mismatch(ids, ledger);
        if (at >= 0) {
            throw new IllegalStateException((at < prefill ? "Prompt" : "Teacher-forced") + " ID " + at + " is " + ids[at]
                    + ", the ledger has " + ledger[at] + " (checked before execution)");
        }
        return Arrays.copyOf(ids, prefill);
    }
}
