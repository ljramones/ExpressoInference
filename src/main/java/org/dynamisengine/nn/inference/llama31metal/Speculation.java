package org.dynamisengine.nn.inference.llama31metal;

/**
 * Prompt-lookup speculation for {@link LlamaModel.Session#generate(int[], int, double, long, Speculation, int...)}
 * (Phase 4): after each drawn token, the session looks up the longest recent n-gram ({@code maxNgram} down to
 * {@code minNgram} tokens) earlier in the generation's context (its prompt and the tokens drawn so far) and proposes the
 * tokens that followed it, at most {@code maxDraft}. One verify pass of {@code 1 + drafts <= 16} rows (C2.2's width)
 * appends the pending token and the drafts and draws a token after every row; drafts are accepted while they equal the
 * draws.
 *
 * <p>Speculation never changes a token or a bit: every row of a pass of at most 16 rows has the logits and KV of decoding
 * it alone (C2.2), and every draw is keyed on its absolute position (C2.7), so a draw is the one plain generation makes at
 * that position. Rejected drafts' KV is truncated. Where the drafter has nothing, a step is plain generation's one-row
 * decode step, pipelined as plain generation pipelines it (Phase 3b). Off unless a caller passes a Speculation.
 */
public record Speculation(int maxDraft, int minNgram, int maxNgram) {
    /** The most drafts one verify pass can carry: 16 rows less the pending token. */
    public static final int MAX_DRAFT = MetalGraph.C24_ROWS - 1;

    public Speculation {
        if (maxDraft < 1 || maxDraft > MAX_DRAFT) throw new IllegalArgumentException("maxDraft must be in 1.." + MAX_DRAFT + ": " + maxDraft);
        if (minNgram < 1 || maxNgram < minNgram || maxNgram > 8)
            throw new IllegalArgumentException("n-gram sizes must satisfy 1 <= minNgram <= maxNgram <= 8: " + minNgram + ", " + maxNgram);
    }

    /** Prompt lookup with up to {@code maxDraft} drafts, matching 3- down to 1-token suffixes. */
    public static Speculation promptLookup(int maxDraft) { return new Speculation(maxDraft, 1, 3); }

    /** Prompt lookup with 7 drafts (8-row verify passes). */
    public static Speculation promptLookup() { return promptLookup(7); }

    /**
     * The drafts for the context {@code tokens[0..length)}: the tokens that followed the most recent earlier occurrence of
     * its longest matching suffix ({@code maxNgram} down to {@code minNgram} tokens), at most {@code limit}; empty when no
     * suffix recurs. Pure host code.
     */
    int[] propose(int[] tokens, int length, int limit) {
        if (limit <= 0) return new int[0];
        for (int n = Math.min(maxNgram, length - 1); n >= minNgram; n--) {
            int suffix = length - n;
            for (int i = suffix - 1; i >= 0; i--) {   // an occurrence ending before the suffix's last token, most recent first
                boolean match = true;
                for (int k = 0; k < n && match; k++) match = tokens[i + k] == tokens[suffix + k];
                if (!match) continue;
                int from = i + n, to = Math.min(length, from + Math.min(limit, maxDraft));
                if (from < to) return java.util.Arrays.copyOfRange(tokens, from, to);
            }
        }
        return new int[0];
    }

    /** What one speculative generation did: verify passes, drafts proposed and drafts accepted. */
    public record Stats(int verifyPasses, int drafted, int accepted) {}
}
