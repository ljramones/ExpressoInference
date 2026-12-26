#!/usr/bin/env python3
"""Phase 4 (item 9a.1): the exact logical bytes of one verify window of m = 1..16 rows, Llama 3.1 8B Q4_K_M.

Logical bytes are what the kernels are asked to read, counted from the GGUF tensor inventory exactly as
bench/report.py counts the decode floor (every tensor except the gathered token embedding, GGML block sizes) and
131,072 B of KV per attended key per row (32 layers x K and V x 8 KV heads x 128 x FP16). Physical DRAM traffic can be
lower (cache reuse); that is measured only with GPU counters, by hand (item 9a.1).

Per kernel class (the assumptions; each is a parameter of the model, not a measurement):
- SKINNY GEMV (q, k, v, o, gate, up, down and the vocabulary head): one pass of m <= 16 rows runs in groups of R rows
  (DMK QuantizedGemm rowsPerLoad; R = 0 is one group of all the rows); each group loads the weights once for its rows,
  so the logical weight bytes are ceil(m / R) x W_skinny (R = 0: 1 x W_skinny). A one-row pass loads them once.
  R = 0 is the "each weight read once per pass for all rows" assumption; the engine's DMK default is R = 4.
- C2.4 attention: row j of the window (0-based) attends K0 + j keys (K0 = the keys row 0 attends), and reads them for
  itself: sum over rows of (K0 + j) x 131,072 B. With a shared read of width w, rows are grouped consecutively in w,
  and each group reads the keys of its last (longest) row once: sum over groups of (K0 + j_last) x 131,072 B.
  The 131,072 B per key counts each KV head once per row (GQA groups share it); see the notes for the 4-query-head case.
- Everything else: the norm weights (attn_norm, ffn_norm, output_norm; F32) and any other non-matrix tensor, read once
  per pass; plus, reported separately and not in the floor, the gathered embedding rows, the KV written, and the logits
  written and read by the sampler.

K0: by default depth + 64, the mean decode position of a 128-token generation, which is the convention of Phase 3's
per-token floor (bench/report.py: KV x (depth + 64)); --k0-offset changes it (e.g. 1 for a window at the first decode
position after a depth-token prefill).

Self-check: m = 1 at 4K and 32K must give Phase 3's per-token floor bytes, 5.163 GB and 8.921 GB (to 3 decimals).

Usage: verify_bytes.py --model GGUF [--depths 4096,32768] [--k0-offset 64] [--bandwidth 498.7]
                       [--measured CSV] [--out DIR]
  GGUF may also come from the environment variable EXPRESSO_GGUF. --measured: a CSV with columns
  depth,rows,rows_per_load,share_width,ms (one verify window's GPU time); each row gets its logical bytes and achieved
  GB/s, flagged where the logical rate exceeds the reference bandwidth (cache reuse, item 9b.9).
"""
import argparse
import csv
import json
import math
import os
import struct
import sys
from pathlib import Path

# GGML block sizes: type id -> (elements per block, bytes per block). The same table as bench/report.py.
BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}
TYPE_NAMES = {0: 'F32', 1: 'F16', 8: 'Q8_0', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}
KV_BYTES_PER_KEY = 131072           # bench/inputs.json engine.kv_bytes_per_token
VOCAB = 128256
SKINNY_KINDS = ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down', 'output')
EXPECTED_FLOOR_GB = {4096: 5.163, 32768: 8.921}   # Phase 3's per-token floor bytes, m = 1, K0 = depth + 64
MAX_ROWS = 16
ROWS_PER_LOAD = (0, 4, 5, 8, 16)    # item 9.1's sweep
SHARE_WIDTHS = (1, 2, 3, 4, 5)      # 1 = no sharing (per-row reads); 2..5 = item 9a.2's widths


def gguf_tensors(path):
    """(name, type, shape) for every tensor, from the GGUF header (bench/report.py's reader, with the shape kept)."""
    with open(path, 'rb') as f:
        def read(fmt):
            n = struct.calcsize(fmt)
            b = f.read(n)
            if len(b) != n:
                raise ValueError('GGUF truncated')
            return struct.unpack('<' + fmt, b)

        def string():
            (n,) = read('Q')
            return f.read(n).decode('utf-8', 'replace')
        sizes = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                (inner,) = read('I'); (n,) = read('Q')
                return [value(inner) for _ in range(n)]
            return read(sizes[t])[0]
        if f.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        read('I')
        (tensors,) = read('Q'); (kvs,) = read('Q')
        for _ in range(kvs):
            string(); (t,) = read('I'); value(t)
        out = []
        for _ in range(tensors):
            name = string(); (dims,) = read('I'); shape = read('Q' * dims); (t,) = read('I'); read('Q')
            out.append((name, t, tuple(shape)))
        return out


def tensor_bytes(t, elements):
    per, size = BLOCKS[t]
    if elements % per:
        raise ValueError(f'{elements} elements is not a whole number of type-{t} blocks')
    return elements // per * size


def inventory(model):
    """Per kind: bytes, tensor count and types; the token embedding separately (gathered, one row per token)."""
    kinds, embd = {}, None
    for name, t, shape in gguf_tensors(model):
        n = math.prod(shape)
        b = tensor_bytes(t, n)
        if name == 'token_embd.weight':
            embd = dict(bytes=b, type=TYPE_NAMES.get(t, str(t)), shape=shape, row_bytes=b // shape[-1])
            continue
        kind = name.split('.')[-2] if name.startswith('blk.') else name.split('.')[0]
        k = kinds.setdefault(kind, dict(bytes=0, tensors=0, types=set()))
        k['bytes'] += b
        k['tensors'] += 1
        k['types'].add(TYPE_NAMES.get(t, str(t)))
    for k in kinds.values():
        k['types'] = sorted(k['types'])
    return kinds, embd


def groups(m, width):
    """Consecutive groups of `width` rows (width 0 or >= m: one group): the 0-based index of each group's last row."""
    if width <= 0 or width >= m:
        return [m - 1]
    return [min(g + width, m) - 1 for g in range(0, m, width)]


def weight_loads(m, r):
    """SKINNY weight loads in one pass of m rows with rowsPerLoad r (0: one group of all the rows)."""
    return 1 if m <= 1 or r <= 0 else math.ceil(m / r)


def window(m, k0, w_skinny, w_other, r=0, share=1):
    """Logical read bytes of one verify window: (skinny weights, other weights, KV read, total)."""
    skinny = weight_loads(m, r) * w_skinny
    kv = sum((k0 + j) for j in groups(m, share)) * KV_BYTES_PER_KEY if share > 1 else \
        sum(k0 + j for j in range(m)) * KV_BYTES_PER_KEY
    return skinny, w_other, kv, skinny + w_other + kv


def gb(x):
    return x / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=os.environ.get('EXPRESSO_GGUF'))
    ap.add_argument('--depths', default='4096,32768')
    ap.add_argument('--k0-offset', type=int, default=64)
    ap.add_argument('--bandwidth', type=float, default=498.7, help='reference read bandwidth, GB/s (Phase 3: 498.7)')
    ap.add_argument('--measured')
    ap.add_argument('--out')
    a = ap.parse_args()
    if not a.model:
        sys.exit('no model: pass --model GGUF or set EXPRESSO_GGUF')
    depths = [int(d) for d in a.depths.split(',')]
    kinds, embd = inventory(a.model)
    missing = [k for k in SKINNY_KINDS if k not in kinds]
    if missing:
        sys.exit(f'GGUF lacks the SKINNY kinds {missing}')
    w_skinny = sum(kinds[k]['bytes'] for k in SKINNY_KINDS)
    w_other = sum(v['bytes'] for k, v in kinds.items() if k not in SKINNY_KINDS)
    w_all = w_skinny + w_other
    bw = a.bandwidth * 1e9
    L = []
    res = dict(model_file_bytes=os.path.getsize(a.model), weights_bytes=w_all, skinny_weight_bytes=w_skinny,
               other_weight_bytes=w_other, kv_bytes_per_key=KV_BYTES_PER_KEY, k0_offset=a.k0_offset,
               bandwidth_gb_s=a.bandwidth, embedding=embd, kinds=kinds, self_check={}, windows={})

    L += ['# Logical bytes per verify window (Phase 4, item 9a.1)', '',
          f'Model: Llama 3.1 8B Instruct Q4_K_M GGUF, {os.path.getsize(a.model):,} bytes (bench/inputs.json pins it by SHA-256).',
          f'K0 (keys attended by row 0) = depth + {a.k0_offset}; row j attends K0 + j keys. '
          f'KV: {KV_BYTES_PER_KEY:,} B per attended key per row. Reference bandwidth {a.bandwidth} GB/s. GB = 1e9 B.', '',
          '## Weight inventory (every tensor except the gathered token embedding, as bench/report.py)', '',
          '| Kind | Class | Tensors | Types | Bytes |', '|---|---|---:|---|---:|']
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]['bytes']):
        cls = 'SKINNY GEMV' if k in SKINNY_KINDS else 'other (norm / non-matrix)'
        L.append(f"| {k} | {cls} | {v['tensors']} | {', '.join(v['types'])} | {v['bytes']:,} |")
    L += [f'| **all** | | | | **{w_all:,}** ({gb(w_all):.6f} GB) |', '',
          f"SKINNY weights W_skinny = {w_skinny:,} B; other weights W_other = {w_other:,} B. "
          f"Token embedding (not in the floor; gathered): {embd['type']}, {embd['bytes']:,} B, {embd['row_bytes']:,} B per row.", '']

    # Self-check against Phase 3's per-token floor
    L += ['## Self-check: m = 1 against Phase 3\'s per-token floor bytes', '',
          '| Depth | K0 | Weights | KV | Total | Expected (Phase 3) | Result |', '|---:|---:|---:|---:|---:|---:|---|']
    ok_all = True
    for d in depths:
        k0 = d + a.k0_offset
        s, o, kv, tot = window(1, k0, w_skinny, w_other)
        exp = EXPECTED_FLOOR_GB.get(d)
        ok = exp is not None and a.k0_offset == 64 and round(gb(tot), 3) == exp
        if exp is not None and a.k0_offset == 64:
            ok_all &= ok
        verdict = 'PASS' if ok else ('n/a (K0 offset is not 64)' if a.k0_offset != 64 or exp is None else 'FAIL')
        L.append(f'| {d:,} | {k0:,} | {gb(s + o):.6f} | {gb(kv):.6f} | {gb(tot):.6f} | {exp if exp else "-"} | {verdict} |')
        res['self_check'][d] = dict(total_bytes=tot, expected_gb=exp, verdict=verdict)
    L += ['']

    for d in depths:
        k0 = d + a.k0_offset
        base = window(1, k0, w_skinny, w_other)[3]
        L += [f'## Depth {d:,} (K0 = {k0:,})', '',
              '### Per-row KV reads (no sharing), SKINNY weights once per pass (R = 0)', '',
              'Ratio = window bytes / one decode step\'s bytes (m = 1). With every draft rejected, a bandwidth-bound pass '
              'commits 1 token for Ratio x a step\'s bytes (throughput 1 / Ratio); it breaks even at Ratio committed tokens.', '',
              '| m (rows) | k (drafts) | SKINNY weights GB | Other weights GB | KV read GB | Total GB | Ratio to m = 1 | '
              'Floor ms | All rejected: 1/Ratio | Break-even committed tokens |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        rows = []
        for m in range(1, MAX_ROWS + 1):
            s, o, kv, tot = window(m, k0, w_skinny, w_other)
            ratio = tot / base
            rows.append(dict(m=m, skinny=s, other=o, kv=kv, total=tot, ratio=ratio))
            L.append(f'| {m} | {m - 1} | {gb(s):.4f} | {gb(o):.4f} | {gb(kv):.4f} | {gb(tot):.4f} | {ratio:.4f} | '
                     f'{tot / bw * 1e3:.3f} | {1 / ratio:.4f} | {ratio:.3f} |')
        res['windows'][d] = dict(k0=k0, per_row_r0=rows)
        L += ['', '### Shared KV read, width w (rows grouped consecutively; each group reads its longest row\'s keys once); '
              'SKINNY R = 0', '', 'Total GB (ratio to m = 1):', '',
              '| m | ' + ' | '.join('per-row' if w == 1 else f'w = {w}' for w in SHARE_WIDTHS) + ' |',
              '|---:|' + '---:|' * len(SHARE_WIDTHS)]
        shared = {}
        for m in range(1, MAX_ROWS + 1):
            cells = []
            for w in SHARE_WIDTHS:
                tot = window(m, k0, w_skinny, w_other, 0, w)[3]
                shared.setdefault(w, []).append(tot)
                cells.append(f'{gb(tot):.3f} ({tot / base:.3f})')
            L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        res['windows'][d]['shared_r0'] = {w: v for w, v in shared.items()}
        L += ['', '### SKINNY rowsPerLoad R: weight loads per pass, ceil(m / R) (R = 0: one)', '',
              '| m | ' + ' | '.join(f'R = {r}' for r in ROWS_PER_LOAD) + ' |', '|---:|' + '---:|' * len(ROWS_PER_LOAD)]
        for m in range(1, MAX_ROWS + 1):
            L.append(f'| {m} | ' + ' | '.join(str(weight_loads(m, r)) for r in ROWS_PER_LOAD) + ' |')
        L += ['', '### k <= 4: ratio to m = 1 for every R x sharing width (the gate\'s range: <= 1.1 marked *)', '']
        matrix = {}
        for m in range(2, 6):
            L += [f'm = {m} (k = {m - 1}):', '', '| R \\ w | ' + ' | '.join('per-row' if w == 1 else f'w = {w}' for w in SHARE_WIDTHS) + ' |',
                  '|---|' + '---:|' * len(SHARE_WIDTHS)]
            for r in ROWS_PER_LOAD:
                cells = []
                for w in SHARE_WIDTHS:
                    ratio = window(m, k0, w_skinny, w_other, r, w)[3] / base
                    matrix[f'm{m}-R{r}-w{w}'] = ratio
                    cells.append(f'{ratio:.3f}{"*" if ratio <= 1.1 else ""}')
                L.append(f'| R = {r} | ' + ' | '.join(cells) + ' |')
            L += ['']
        res['windows'][d]['k_le_4_matrix'] = matrix

    # Separately reported, not in the floor
    L += ['## Reported separately (not in the floor or the ratios)', '',
          '| Per window of m rows | Bytes |', '|---|---:|',
          f"| Embedding rows gathered (read) | m x {embd['row_bytes']:,} |",
          f'| KV written | m x {KV_BYTES_PER_KEY:,} |',
          f'| Logits written (FP32) and read by the sampler | 2 x m x {VOCAB * 4:,} |',
          '| Activations between kernels | O(m x 4096 x 2) per kernel, ignored |', '']

    L += ['## Notes on the assumptions', '',
          '- **SKINNY R.** DMK\'s default rowsPerLoad is 4 (`-Ddynamismlkernels.skinny.rowsPerLoad`; 0 = one group of '
          'the rows tier). With R = 4, a 5-row pass (k = 4) loads the weights twice logically; whether the second load '
          'reaches DRAM depends on whether the two row groups\' threadgroups run close enough together to hit the cache. '
          'Item 9.1\'s R sweep measures it; the logical model counts both loads.',
          '- **GQA.** 131,072 B per key counts each of the 8 KV heads once per row. If the deployed C2.4 kernel reads a KV '
          'head once per query head (4 query heads per KV head), the kernel issues 4x these KV bytes and the cache serves '
          'the repeats; the floor convention (Phase 3) and this table count the minimum, once per row.',
          '- **K0.** The ratios use K0 = depth + 64 for every row count, so they compare windows at the same position. A '
          'measured window at another position takes its own K0 (`--k0-offset`).',
          '- **Bandwidth-bound reading.** A ratio is a time ratio only while every class is bandwidth-bound at the same '
          'achieved rate. Past about 5-9 rows SKINNY becomes compute-bound (roadmap, Phase 4 risks), and a shared KV read '
          'can make C2.4 compute-bound (the exp shows: Phase 3 design note, item 17.A); bytes cannot show either.', '']

    if a.measured:
        L += ['## Measured windows: achieved logical GB/s', '',
              '| Depth | m | R | w | ms | Logical GB | Logical GB/s | Note |', '|---:|---:|---:|---:|---:|---:|---:|---|']
        res['measured'] = []
        with open(a.measured, newline='') as f:
            for row in csv.DictReader(f):
                d, m = int(row['depth']), int(row['rows'])
                r, w, ms = int(row.get('rows_per_load') or 0), int(row.get('share_width') or 1), float(row['ms'])
                tot = window(m, d + a.k0_offset, w_skinny, w_other, r, w)[3]
                rate = gb(tot) / (ms / 1e3)
                note = f'exceeds {a.bandwidth} GB/s: cache reuse' if rate > a.bandwidth else ''
                L.append(f'| {d:,} | {m} | {r} | {w} | {ms:.3f} | {gb(tot):.4f} | {rate:.1f} | {note} |')
                res['measured'].append(dict(depth=d, rows=m, rows_per_load=r, share_width=w, ms=ms, logical_bytes=tot,
                                            gb_s=rate, exceeds_reference=rate > a.bandwidth))
        L += ['']

    L += ['## Self-check verdict', '', f"**{'PASS' if ok_all else 'FAIL'}**: m = 1 reproduces Phase 3's per-token floor bytes "
          '(5.163 GB at 4K, 8.921 GB at 32K).' if a.k0_offset == 64 else 'n/a: K0 offset is not 64.', '']
    res['self_check_pass'] = ok_all
    text = '\n'.join(L) + '\n'
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'verify-bytes.md').write_text(text)
        (out / 'verify-bytes.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
    sys.stdout.write(text)
    if a.k0_offset == 64 and not ok_all:
        sys.exit(1)


if __name__ == '__main__':
    main()
