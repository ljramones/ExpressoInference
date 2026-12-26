#!/usr/bin/env python3
"""Builds Phase 4's four pinned workloads (item 9b.6) at 4K and 32K: prompt token ids, the expected continuation and a
record per workload and depth, then SHA256SUMS. Deterministic: the same inputs give the same bytes.

Inputs (both pinned by SHA-256; the build refuses anything else):
  --tokens  bench/fixtures/tokens-32k.csv of the ExpressoInference repository (PR #5's token inventory, the
            qualification's prompt source: tokenized DynamisGPU documentation, Apache-2.0, in the repository).
  --model   the Llama 3.1 8B Instruct Q4_K_M GGUF (bench/inputs.json); only its tokenizer metadata is read (the
            vocabulary, to look up the generated material's token ids and to render text previews).

The four workloads (README.md has the properties and how each is verified):
  w1-high-acceptance       a document followed by its own start again: the model continues the copy (input-grounded).
  w2-no-match              counting, one 5-digit number per line: every 3-gram is new, so a drafter with minNgram >= 3
                           finds nothing (1- and 2-grams recur: see the README).
  w3-immediate-rejection   a random sequence over 6 one-token words, then its start again: the model continues the
                           copy, and every continuation token is chosen so that the drafter's first draft is wrong for
                           every n-gram size up to 3 (4 where the 4-gram recurs after the first copy).
  w4-alternating           as w3, but the continuation alternates: stretches that follow the reference drafter's drafts
                           (accepted) and stretches chosen as in w3 (rejected), on a fixed seeded schedule.

Usage: build_workloads.py --tokens CSV --model GGUF --out DIR
"""
import argparse
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter_sim as ds  # noqa: E402

TOKENS_SHA = 'd06c91e17fb9ed318b48cb02339eae7c344c9273afd6d992cf533e4ea6ad8ed4'   # bench/inputs.json tokens.32k
MODEL_SHA = '667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'    # bench/inputs.json model (not re-hashed)
BOS, NL, NLNL = 128000, 198, 271
DEPTHS = (4096, 32768)
REGION = 512            # continuation tokens available after the prompt (copy workloads) / written (counting)
N_REF = 128             # the reference generation length for the predicted properties (the qualification's)
WORDS = ('red', 'green', 'blue', 'black', 'white', 'brown')   # one token each, with the leading space
CONFIGS = [ds.Config(7, 1, 3), ds.Config(3, 1, 3), ds.Config(15, 1, 3), ds.Config(1, 1, 3), ds.Config(7, 1, 1),
           ds.Config(7, 1, 2), ds.Config(7, 2, 3), ds.Config(7, 3, 3), ds.Config(7, 1, 4), ds.Config(7, 4, 4),
           ds.Config(15, 8, 8)]


# ------------------------------------------------------------------ inputs

def sha256_file(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ids_sha(ids):
    """The qualification campaign's id hash, the same in every engine: SHA-256 of "a,b,c" (UTF-8)."""
    return hashlib.sha256(','.join(str(int(t)) for t in ids).encode()).hexdigest()


def read_inventory(path):
    lines = Path(path).read_text().splitlines()
    if lines[0] != 'position,input_token':
        raise ValueError('not the token inventory')
    ids = []
    for i, line in enumerate(lines[1:]):
        pos, tok = line.split(',')
        if int(pos) != i:
            raise ValueError(f'position {i}')
        ids.append(int(tok))
    return ids


def gguf_vocab(path):
    """tokenizer.ggml.tokens (and model / BOS) from the GGUF header; tensors are never read."""
    want = {'tokenizer.ggml.tokens', 'tokenizer.ggml.model', 'tokenizer.ggml.bos_token_id'}
    got = {}
    with open(path, 'rb') as f:
        def rd(n):
            b = f.read(n)
            if len(b) != n:
                raise ValueError('GGUF truncated')
            return b

        def u32():
            return struct.unpack('<I', rd(4))[0]

        def u64():
            return struct.unpack('<Q', rd(8))[0]
        scalar = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}

        def value(t):
            if t in scalar:
                return struct.unpack(scalar[t], rd(struct.calcsize(scalar[t])))[0]
            if t == 8:
                return rd(u64())
            if t == 9:
                et, n = u32(), u64()
                return [value(et) for _ in range(n)]
            raise ValueError(f'GGUF value type {t}')
        if rd(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        u32(); u64()
        for _ in range(u64()):
            key = rd(u64()).decode()
            v = value(u32())
            if key in want:
                got[key] = v
            if want <= set(got):
                break
    if got.get('tokenizer.ggml.model') != b'gpt2' or got.get('tokenizer.ggml.bos_token_id') != BOS:
        raise ValueError('not the Llama 3 byte-level BPE vocabulary')
    return [t.decode('utf-8') for t in got['tokenizer.ggml.tokens']]


def byte_decoder():
    """GPT-2's bytes_to_unicode, inverted (as the qualification's prompt.py)."""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Vocab:
    def __init__(self, pieces):
        self.pieces = pieces
        self.ids = {p: i for i, p in enumerate(pieces)}
        self.dec = byte_decoder()
        self.enc = {v: k for k, v in self.dec.items()}
        self.sha = hashlib.sha256('\n'.join(pieces).encode('utf-8')).hexdigest()

    def id(self, text):
        """The id of the single token whose bytes are `text` (refuses when there is none)."""
        piece = ''.join(self.enc[b] for b in text.encode('utf-8'))
        if piece not in self.ids:
            raise ValueError(f'{text!r} is not one token')
        return self.ids[piece]

    def text(self, ids):
        out = b''
        for t in ids:
            if t >= BOS:
                out += f'<special {t}>'.encode()
            else:
                out += bytes(self.dec[c] for c in self.pieces[t])
        return out.decode('utf-8', 'replace')


def seed_of(name, depth):
    """A fixed seed per workload and depth: the first 8 bytes of SHA-256("phase4/NAME/DEPTH")."""
    return int(hashlib.sha256(f'phase4/{name}/{depth}'.encode()).hexdigest()[:16], 16)


# ------------------------------------------------------------------ the workloads

def w1_high_acceptance(inv, vocab, depth):
    """[BOS] + A + "\\n\\n" + A[0:r], A = the inventory's text tokens 1..h; the copy continues with A[r:]."""
    text = inv[1:]
    target_h = (depth - 2 + REGION) // 2
    # A ends with a word token (letters, optional leading space), so "A\\n\\n" tokenizes as A then "\\n\\n" (canonical)
    for h in range(target_h, target_h - 64, -1):
        piece = vocab.pieces[text[h - 1]]
        word = piece[1:] if piece.startswith('Ġ') else piece
        if word.isascii() and word.isalpha():
            break
    else:
        raise ValueError('no word token near the cut')
    r = depth - 2 - h
    a = text[:h]
    prompt = [BOS] + a + [NLNL] + a[:r]
    expected = a[r:r + (h - r)]
    params = dict(source='inventory text tokens 1..h (A)', h=h, r=r, separator='"\\n\\n" (271)',
                  layout='[BOS] + A + "\\n\\n" + A[0:r]', expected='A[r:h] (the copy continues)')
    return prompt, expected, params


def count_line(n, vocab):
    """One line "NNNNN\\n": tokens "NNN", "NN", "\\n" (Llama 3 splits a digit run into groups of 3 from the left)."""
    s = str(n)
    return [vocab.id(s[:3]), vocab.id(s[3:]), NL]


def build_w2(vocab, depth):
    """[BOS] + lines "NNNNN\\n" from 10000; at 32K the prompt ends inside a number (its first 3 digits)."""
    line = count_line
    toks, n = [BOS], 10000
    while len(toks) < depth:
        toks += line(n, vocab)
        n += 1
    prompt = toks[:depth]
    cont = toks[depth:]
    while len(cont) < REGION:
        cont += line(n, vocab)
        n += 1
    expected = cont[:REGION]
    params = dict(source='generated: decimal counting', first_number=10000, line='"NNNNN\\n" = tokens "NNN", "NN", "\\n"',
                  prompt_ends=('after a full line' if len(toks) == depth else 'inside a number (its first 3 digits)'),
                  expected='the counting continues')
    return prompt, expected, params


def colours(vocab):
    return [vocab.id(' ' + w) for w in WORDS]


def recent_successors(idx, ctx, length, recent_from, max_n=4):
    """For n = 1..max_n: the token after the most recent earlier occurrence of the context's last n tokens, if that
    occurrence starts at or after recent_from (after the first copy); and whether each n-gram was found there."""
    succ, found = {}, {}
    for n in range(1, max_n + 1):
        i = idx.occurrence(n, length)
        found[n] = i is not None and i >= recent_from
        if found[n]:
            succ[n] = ctx[i + n]
    return succ, found


def build_copy_adversarial(vocab, depth, name, schedule=None):
    """w3 (schedule None) and w4: [BOS] + S + "\\n\\n" + S[0:r]; S[0:r] uniform over the 6 words; S[r:h] built against
    the drafter as the model copies it. Rejected positions take a word that differs from the successor of the most
    recent occurrence (after the first copy) of the last n tokens for every n = 1..3, and 4 where that 4-gram occurs
    after the first copy. With schedule (w4), accept stretches follow the reference drafter's drafts instead."""
    rng = random.Random(seed_of(name, depth))
    alpha = colours(vocab)
    h = (depth - 2 + REGION) // 2
    r = depth - 2 - h
    for attempt in range(100):
        head = [rng.choice(alpha) for _ in range(r)]
        grams = {tuple(head[i:i + 3]) for i in range(r - 2)}
        if len(grams) == len(alpha) ** 3:
            break
    else:
        raise ValueError('S[0:r] does not hold every 3-gram')
    s = head + [-1] * (h - r)                       # -1: not yet chosen (never equal to a token)
    prompt = [BOS] + s + [NLNL] + s[:r]             # the first copy holds placeholders until the end
    recent_from = 1 + h + 1                         # the second copy's first position
    ctx = list(prompt)
    idx = ds.Index(ctx)
    phases, robust4 = [], 0
    pattern = list(schedule) if schedule else None
    mode, left = ('reject', None) if pattern is None else (pattern[0][0], pattern[0][1])
    pi = 0
    # S[r] is drawn by the prompt's last pass (no drafter consultation before it): any word
    s[r] = rng.choice(alpha)
    ctx.append(s[r])
    j = r + 1
    ref = ds.REFERENCE
    while j < h:
        length = len(ctx)
        succ, found = recent_successors(idx, ctx, length, recent_from)
        if not all(found[n] for n in (1, 2, 3)):
            raise AssertionError(f'{name} {depth}: an n-gram (n <= 3) is missing after the first copy at {j}')
        if mode == 'accept':
            d, n, i = idx.propose(ref, length, ref.max_draft)
            take = d[:h - j]
            for t in take:
                s[j] = t
                ctx.append(t)
                j += 1
            if j < h:   # the token drawn after the last draft: the copy goes on (the occurrence's next token)
                nxt = ctx[i + n + len(take)] if i + n + len(take) < len(ctx) else rng.choice(alpha)
                if nxt < 0:
                    nxt = rng.choice(alpha)
                s[j] = nxt
                ctx.append(nxt)
                j += 1
            phases.append('A')
        else:
            banned = {succ[n] for n in (1, 2, 3)}
            if found[4]:
                banned.add(succ[4])
                robust4 += 1
            choices = [t for t in alpha if t not in banned]
            t = rng.choice(choices)
            s[j] = t
            ctx.append(t)
            j += 1
            phases.append('R')
        if pattern is not None:
            left -= 1
            if left == 0:
                pi = (pi + 1) % len(pattern)
                mode, left = pattern[pi]
    prompt = [BOS] + s + [NLNL] + s[:r]
    expected = s[r:h]
    assert -1 not in prompt and -1 not in expected
    params = dict(source='generated: a seeded random sequence over 6 one-token words', words=[' ' + w for w in WORDS],
                  word_ids=alpha, seed=f'SHA-256("phase4/{name}/{depth}")[:16] as an integer', h=h, r=r,
                  separator='"\\n\\n" (271)', layout='[BOS] + S + "\\n\\n" + S[0:r]', expected='S[r:h] (the copy continues)',
                  construction_steps=''.join(phases), rejected_positions_also_robust_to_4grams=robust4)
    if schedule:
        params['schedule'] = [list(p) for p in schedule]
    return prompt, expected, params


def w4_schedule(depth):
    """A fixed seeded schedule: (mode, count) pairs, count = verify passes for 'accept' and steps for 'reject'."""
    rng = random.Random(seed_of('w4-alternating-schedule', depth))
    out = []
    for _ in range(64):
        out.append(('accept', rng.choice((1, 2, 3, 4))))
        out.append(('reject', rng.choice((1, 2, 4, 8))))
    return out


# ------------------------------------------------------------------ predicted properties

def predict(prompt, expected, n_new=N_REF):
    """Replays the drafter over the expected continuation (as if the model reproduces it exactly) for each config."""
    out = expected[:n_new]
    res = {}
    for cfg in CONFIGS:
        for pipelined in (True, False):
            sim = ds.simulate(prompt, out, n_new, cfg, pipelined)
            s = ds.summary(sim)
            s['verify_pattern'] = ds.verify_pattern(sim)
            res[f'{cfg.name()}-{"pipelined" if pipelined else "unpipelined"}'] = s
    return res


def write_ids(path, ids):
    path.write_text('\n'.join(str(t) for t in ids) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if sha256_file(a.tokens) != TOKENS_SHA:
        sys.exit(f'{a.tokens} is not the pinned token inventory ({TOKENS_SHA[:12]})')
    inv = read_inventory(a.tokens)
    if inv[0] != BOS or any(t >= BOS for t in inv[1:]):
        sys.exit('the inventory must be BOS then text tokens')
    vocab = Vocab(gguf_vocab(a.model))
    for t, piece in ((NL, 'Ċ'), (NLNL, 'ĊĊ')):
        if vocab.pieces[t] != piece:
            sys.exit(f'vocabulary: token {t} is {vocab.pieces[t]!r}, not {piece!r}')
    out = Path(a.out)
    built = []
    for depth in DEPTHS:
        work = {
            'w1-high-acceptance': w1_high_acceptance(inv, vocab, depth),
            'w2-no-match': build_w2(vocab, depth),
            'w3-immediate-rejection': build_copy_adversarial(vocab, depth, 'w3-immediate-rejection'),
            'w4-alternating': build_copy_adversarial(vocab, depth, 'w4-alternating', w4_schedule(depth)),
        }
        for name, (prompt, expected, params) in work.items():
            if len(prompt) != depth or prompt[0] != BOS or any(t >= BOS for t in prompt[1:] + expected):
                sys.exit(f'{name} {depth}: bad prompt')
            d = out / name / str(depth)
            d.mkdir(parents=True, exist_ok=True)
            write_ids(d / 'prompt-ids.txt', prompt)
            write_ids(d / 'expected-ids.txt', expected)
            rec = dict(workload=name, depth=depth, prompt_tokens=len(prompt), expected_tokens=len(expected),
                       prompt_ids_sha256=ids_sha(prompt), expected_ids_sha256=ids_sha(expected),
                       prompt_file_sha256=sha256_file(d / 'prompt-ids.txt'),
                       expected_file_sha256=sha256_file(d / 'expected-ids.txt'),
                       model_sha256=MODEL_SHA, vocabulary_sha256=vocab.sha, inventory_sha256=TOKENS_SHA,
                       construction=params,
                       prompt_text_tail=vocab.text(prompt[-48:]), expected_text_head=vocab.text(expected[:48]),
                       predicted_n=N_REF, predicted=predict(prompt, expected))
            (d / 'record.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False) + '\n')
            built.append(d)
            ref = rec['predicted']['k7-n1..3-pipelined']
            print(f'{name:24s} {depth:6d}: prompt {rec["prompt_ids_sha256"][:12]}  reference drafter: '
                  f'{ref["stats"]}, consultations {ref["consultations"]}')
    # SHA256SUMS over every file of the workload set (content, records, the scripts)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts)
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256_file(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
    print(f'SHA256SUMS: {len(files)} files')


if __name__ == '__main__':
    main()
