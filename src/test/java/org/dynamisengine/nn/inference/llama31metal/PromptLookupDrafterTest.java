package org.dynamisengine.nn.inference.llama31metal;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Phase 4: the prompt-lookup drafter's matching, host only (no device). */
class PromptLookupDrafterTest {
    @Test void proposesWhatFollowedTheMostRecentLongestMatch() {
        var spec = new Speculation(4, 1, 3);
        // ... 7 8 9 [10 11 12 13] ... 7 8 9 -> the 3-gram "7 8 9" recurs: propose what followed it
        int[] t = {1, 7, 8, 9, 10, 11, 12, 13, 2, 3, 7, 8, 9};
        assertArrayEquals(new int[] {10, 11, 12, 13}, spec.propose(t, t.length, 15));
        assertArrayEquals(new int[] {10, 11}, spec.propose(t, t.length, 2), "the caller's limit");
    }

    @Test void prefersTheLongestSuffixThenTheMostRecentOccurrence() {
        var spec = new Speculation(3, 1, 3);
        // "8 9" occurs twice; the 3-gram "5 8 9" only once (earlier): the 3-gram wins
        int[] t = {5, 8, 9, 40, 41, 6, 8, 9, 50, 51, 5, 8, 9};
        assertArrayEquals(new int[] {40, 41, 6}, spec.propose(t, t.length, 15));
        // without the 3-gram, the most recent 2-gram occurrence ("8 9" before 50) wins
        int[] u = {5, 8, 9, 40, 41, 6, 8, 9, 50, 51, 7, 8, 9};
        assertArrayEquals(new int[] {50, 51, 7}, spec.propose(u, u.length, 15));
    }

    @Test void noRecurrenceMeansNoDrafts() {
        var spec = Speculation.promptLookup();
        int[] t = {1, 2, 3, 4, 5, 6};
        assertEquals(0, spec.propose(t, t.length, 15).length);
        assertEquals(0, spec.propose(new int[] {9}, 1, 15).length);
        assertEquals(0, spec.propose(new int[] {9, 9, 9}, 3, 0).length, "a zero limit");
    }

    @Test void onlyTheGivenLengthIsContext() {
        var spec = new Speculation(4, 1, 2);
        int[] t = {3, 4, 5, 6, 3, 4, 99, 99};   // the tail past length is unused buffer
        assertArrayEquals(new int[] {5, 6, 3, 4}, spec.propose(t, 6, 15), "the continuation may run into the suffix; the 99s are never read");
    }

    @Test void widthIsBoundedBySixteenRows() {
        assertThrows(IllegalArgumentException.class, () -> new Speculation(16, 1, 3));
        assertThrows(IllegalArgumentException.class, () -> new Speculation(0, 1, 3));
        assertThrows(IllegalArgumentException.class, () -> new Speculation(4, 3, 2));
        assertEquals(15, Speculation.MAX_DRAFT);
    }
}
