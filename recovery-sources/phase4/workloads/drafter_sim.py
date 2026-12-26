#!/usr/bin/env python3
"""A host-side replay of the Phase 4 prompt-lookup drafter and the speculative generate() loop (CPU only, stdlib).

Speculation never changes a token: the speculative output equals plain generation's (the Phase 4 bits gate). The
drafter is deterministic over the generation's context (the prompt passed to generate() plus the tokens drawn so far).
So, given the prompt and plain generation's tokens, every drafter consultation, verify pass and acceptance of a
speculative run can be replayed exactly on the CPU. This module mirrors, line for line:

- Speculation.propose (p4/groundwork-port b2afabd): the longest suffix of maxNgram down to minNgram tokens, its most
  recent earlier occurrence (ending before the suffix's last token), and the tokens that followed it, at most
  min(limit, maxDraft); none when no suffix recurs.
- LlamaModel.Session.Speculating.run/verify/drafts (same commit): pipelined and unpipelined, including the step that goes
  ahead while the drafter has nothing (rules 1 and 2: not when the next position takes a KV page, i.e. when the
  session length is a multiple of 64, and not past the token limit), drafts found while a step is in flight (that step
  completes as a plain step), and the counters of Speculation.Stats (verifyPasses, drafted, accepted).

Assumptions of the replay (each checked against the engine's own counters in the untimed GPU check; a mismatch fails
closed): a fresh session (generate() over the whole prompt from an empty session), no admission, a KV ceiling that
never refuses a verify pass (graph.fits is true), KV pages of 64 tokens.

Its per-consultation classes are the counters the engine does not expose yet (see the workloads README):
  no-match              the drafter proposed nothing (limit > 0)
  limit                 no proposal possible: no token left to draft (the generation's last token)
  suppressed-in-flight  the drafter proposed drafts, but a step was already in flight: a plain step drew the token
  verify                a verify pass of 1 + k rows; a = accepted drafts (a = 0: immediate rejection)

Usage: drafter_sim.py --self-test
"""
import random
import sys

EOG = (128001, 128008, 128009)
PAGE = 64
MAX_DRAFT = 15


class Config:
    """Speculation(maxDraft, minNgram, maxNgram), with the record's checks."""

    def __init__(self, max_draft, min_n, max_n):
        if not 1 <= max_draft <= MAX_DRAFT:
            raise ValueError(f'maxDraft must be in 1..{MAX_DRAFT}: {max_draft}')
        if min_n < 1 or max_n < min_n or max_n > 8:
            raise ValueError(f'n-gram sizes must satisfy 1 <= minNgram <= maxNgram <= 8: {min_n}, {max_n}')
        self.max_draft, self.min_n, self.max_n = max_draft, min_n, max_n

    def name(self):
        return f'k{self.max_draft}-n{self.min_n}..{self.max_n}'

    def __repr__(self):
        return f'Speculation({self.max_draft}, {self.min_n}, {self.max_n})'


REFERENCE = Config(7, 1, 3)   # Speculation.promptLookup(): the port's default


def propose_brute(cfg, tokens, length, limit):
    """Speculation.propose, transcribed (O(length) per n): the reference for the indexed version."""
    if limit <= 0:
        return []
    for n in range(min(cfg.max_n, length - 1), cfg.min_n - 1, -1):
        suffix = length - n
        for i in range(suffix - 1, -1, -1):
            if tokens[i:i + n] == tokens[suffix:suffix + n]:
                frm = i + n
                to = min(length, frm + min(limit, cfg.max_draft))
                if frm < to:
                    return tokens[frm:to]
    return []


class Index:
    """For n = 1..8: each n-gram's most recent start among the n-grams that end before the context's last token."""

    def __init__(self, tokens):
        self.t = tokens          # shared, appended to by the caller
        self.last = [None] + [dict() for _ in range(8)]
        self.upto = 0            # n-grams ending at positions < upto are indexed

    def _advance(self, length):
        # index every n-gram ending at position e <= length - 2
        while self.upto <= length - 2:
            e = self.upto
            for n in range(1, 9):
                s = e - n + 1
                if s < 0:
                    break
                self.last[n][tuple(self.t[s:e + 1])] = s
            self.upto += 1

    def occurrence(self, n, length):
        """The most recent start i < length - n of the context's last n tokens, or None."""
        self._advance(length)
        return self.last[n].get(tuple(self.t[length - n:length]))

    def propose(self, cfg, length, limit):
        """Speculation.propose; returns (drafts, n, start) with n = start = None when there are none."""
        if limit <= 0:
            return [], None, None
        for n in range(min(cfg.max_n, length - 1), cfg.min_n - 1, -1):
            i = self.occurrence(n, length)
            if i is not None:
                frm = i + n
                to = min(length, frm + min(limit, cfg.max_draft))
                if frm < to:
                    return self.t[frm:to], n, i
        return [], None, None


def simulate(prompt, out, n_new, cfg, pipelined, capacity=None, stops=()):
    """Replays one speculative generate(prompt, n_new, ..., cfg) whose plain output is `out`.

    Returns a dict: the Stats counters, the steps submitted ahead (pipelined), the per-consultation events and each
    emitted token's origin. `out` must hold every token the generation draws (plain generation's tokens; it ends where
    plain generation ends: at n_new tokens, or at an end-of-generation or stop token).
    """
    capacity = capacity if capacity is not None else len(prompt) + n_new + 64
    ctx = list(prompt)
    idx = Index(ctx)
    known = len(prompt)
    count = 0
    seq = len(prompt)          # KV positions of the session, steps in flight included
    passes = drafted = accepted = ahead_steps = 0
    events, origin = [], []

    def emit(tok, how):
        nonlocal count, known
        if count >= len(out) or out[count] != tok:
            raise AssertionError(f'replay drew {tok} at {count}, plain generation has {out[count] if count < len(out) else None}')
        ctx.append(tok)
        known += 1
        count += 1
        origin.append(how)
        return tok in EOG or tok in stops or count == n_new

    def drafts():
        limit = min(n_new - count - 1, capacity - seq - 1)
        d, n, i = idx.propose(cfg, known, min(limit, cfg.max_draft))
        return d, limit, n, i

    current = pipelined        # the prompt's last pass, in flight
    nxt = False
    token = None if pipelined else out[0]
    how = 'prompt'
    ahead = True
    while True:
        if current:
            if ahead and count + 1 < n_new and seq % PAGE != 0:
                nxt = True
                seq += 1
                ahead_steps += 1
            current = False
            token = out[count]
        if emit(token, how):
            break
        d, limit, n, i = drafts()
        ahead = len(d) == 0
        ev = dict(at=count, context=known, limit=limit)
        if nxt:
            ev['kind'] = 'suppressed-in-flight' if d else ('no-match' if limit > 0 else 'limit')
            if d:
                ev.update(k=len(d), n=n)
            current, nxt, how = True, False, 'plain-ahead'
        elif d:
            base = seq
            seq = base + 1 + len(d)
            passes += 1
            drafted += len(d)
            a = 0
            while a < len(d) and count + a < len(out) and out[count + a] == d[a]:
                a += 1
            accepted += a
            ev.update(kind='verify', k=len(d), a=a, n=n)
            events.append(ev)
            ended = False
            for q in range(a):
                if emit(d[q], 'accepted-draft'):
                    ended = True
                    break
            if ended:
                break
            seq = base + 1 + a
            token, how = out[count], 'verify-draw'
            continue
        else:
            ev['kind'] = 'no-match' if limit > 0 else 'limit'
            if pipelined:
                current = True
            else:
                token = out[count]
            seq += 1
            how = 'plain'
        events.append(ev)
    kinds = {}
    for e in events:
        kinds[e['kind']] = kinds.get(e['kind'], 0) + 1
    verifies = [e for e in events if e['kind'] == 'verify']
    return dict(config=repr(cfg), pipelined=pipelined, tokens=count,
                stats=dict(verifyPasses=passes, drafted=drafted, accepted=accepted),
                ahead_steps=ahead_steps if pipelined else None,
                consultations=kinds,
                verify_immediate_rejections=sum(1 for e in verifies if e['a'] == 0),
                verify_full_acceptances=sum(1 for e in verifies if e['a'] == e['k']),
                verify_partial=sum(1 for e in verifies if 0 < e['a'] < e['k']),
                acceptance_rate=accepted / drafted if drafted else None,
                tokens_per_verify=(accepted + passes) / passes if passes else None,
                events=events, origin=origin)


def summary(sim):
    """The headline figures of one replay (no per-event lists)."""
    return {k: v for k, v in sim.items() if k not in ('events', 'origin')}


def verify_pattern(sim):
    """The verify passes as a string: A = all drafts accepted, R = immediate rejection, P = partial; '.' = a plain step."""
    s = []
    for e in sim['events']:
        if e['kind'] == 'verify':
            s.append('A' if e['a'] == e['k'] else 'R' if e['a'] == 0 else 'P')
        else:
            s.append('.')
    return ''.join(s)


# ------------------------------------------------------------------ self-test

def self_test():
    # PromptLookupDrafterTest's cases (the port's CPU test), through both versions
    cases = [
        (Config(4, 1, 3), [1, 7, 8, 9, 10, 11, 12, 13, 2, 3, 7, 8, 9], None, 15, [10, 11, 12, 13]),
        (Config(4, 1, 3), [1, 7, 8, 9, 10, 11, 12, 13, 2, 3, 7, 8, 9], None, 2, [10, 11]),
        (Config(3, 1, 3), [5, 8, 9, 40, 41, 6, 8, 9, 50, 51, 5, 8, 9], None, 15, [40, 41, 6]),
        (Config(3, 1, 3), [5, 8, 9, 40, 41, 6, 8, 9, 50, 51, 7, 8, 9], None, 15, [50, 51, 7]),
        (Config(7, 1, 3), [1, 2, 3, 4, 5, 6], None, 15, []),
        (Config(7, 1, 3), [9], None, 15, []),
        (Config(7, 1, 3), [9, 9, 9], None, 0, []),
        (Config(4, 1, 2), [3, 4, 5, 6, 3, 4, 99, 99], 6, 15, [5, 6, 3, 4]),
    ]
    for cfg, t, length, limit, want in cases:
        length = len(t) if length is None else length
        got_b = propose_brute(cfg, t, length, limit)
        got_i = Index(list(t)).propose(cfg, length, limit)[0]
        assert got_b == want, (cfg, t, got_b, want)
        assert got_i == want, (cfg, t, got_i, want)
    # random agreement, growing contexts (the way the replay uses the index)
    rng = random.Random(20261215)
    for trial in range(300):
        cfg = Config(rng.randint(1, 15), *sorted(rng.sample(range(1, 9), 2)) if rng.random() < 0.5 else (rng.randint(1, 3),) * 2)
        alpha = rng.choice([2, 3, 6, 20, 1000])
        t = [rng.randrange(alpha) for _ in range(rng.randint(1, 120))]
        idx = Index(t)
        base = len(t)
        for step in range(30):
            length = len(t)
            limit = rng.randint(0, 16)
            assert idx.propose(cfg, length, limit)[0] == propose_brute(cfg, t, length, limit), (trial, step, cfg)
            t.append(rng.randrange(alpha))
    # a replay: plain output that repeats the prompt is accepted, and the counters add up
    prompt = [128000] + [1000 + i % 24 for i in range(200)]
    out = [1000 + (200 + i) % 24 for i in range(64)]
    for pipelined in (False, True):
        sim = simulate(prompt, out, 64, REFERENCE, pipelined)
        st = sim['stats']
        assert sim['tokens'] == 64
        assert st['accepted'] > 0 and st['accepted'] == st['drafted'], st
        assert st['accepted'] + st['verifyPasses'] + sum(1 for o in sim['origin'] if o in ('prompt', 'plain', 'plain-ahead')) == 64
    # random prompt, 8-gram drafter: no proposals; pipelined steps go ahead except at page boundaries
    prompt = [128000] + [rng.randrange(1000, 21000) for _ in range(4095)]
    out = [rng.randrange(1000, 21000) for _ in range(64)]
    sim = simulate(prompt, out, 64, Config(15, 8, 8), True)
    assert sim['stats']['verifyPasses'] == 0
    assert sim['ahead_steps'] == 62, sim['ahead_steps']   # 63 decode steps, minus the one at position 4096 (a new page)
    print('drafter_sim self-test: PASS')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    else:
        sys.exit(__doc__)
