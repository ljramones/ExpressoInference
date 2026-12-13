package org.dynamisengine.nn.inference.llama31metal;

/**
 * The engine's typed refusal when KV doesn't fit under the model's ceiling (Phase 2b): thrown by
 * {@link LlamaModel.Session#admit} and before a pass that would need more pages than the ceiling allows, before any GPU
 * work, so nothing changes and the model stays usable.
 */
public final class KvCapacityException extends RuntimeException {
    private final int pagesNeeded, pagesFree, ceilingPages;

    KvCapacityException(int pagesNeeded, int pagesFree, int ceilingPages, long pageBytes) {
        super("KV doesn't fit: " + pagesNeeded + " pages needed, " + pagesFree + " free under a ceiling of " + ceilingPages
                + " pages (" + ceilingPages * pageBytes / 1_000_000 + " MB)");
        this.pagesNeeded = pagesNeeded;
        this.pagesFree = pagesFree;
        this.ceilingPages = ceilingPages;
    }

    public int pagesNeeded() { return pagesNeeded; }
    /** Free pages under the ceiling: in the pools now, plus what growth could still add. */
    public int pagesFree() { return pagesFree; }
    public int ceilingPages() { return ceilingPages; }
}
