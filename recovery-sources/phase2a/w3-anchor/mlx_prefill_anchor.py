"""Phase 2a W3 anchor: MLX's fused attention (mx.fast.scaled_dot_product_attention) at the prefill anchor shapes.

Llama 3.1 8B attention: 32 query heads, 8 KV heads (GQA 4), D = 128, FP16, causal (lower-right aligned: the rows are
the last positions of the keys). Cells: 512-row chunks over 512..32768 keys; 64/128/256-row appends over 8K and 32K
prefixes. With --cold, every call reads its own copy of Q, K and V, cycling through copies totalling at least 512 MiB,
so no call finds its inputs in the system-level cache. Each cell is timed steady state: independent calls queued back to back until at least 0.3 s of GPU work, one
mx.eval, mean per call; the median of 3. Stability rule (Larry, 2026-12-10): repeated until two consecutive measurements
agree within 1% (at most 8). Prints one JSON line per cell. Run with the pinned MLX venv, under the GPU lock.
"""
import json
import statistics
import sys
import time

import mlx.core as mx

CELLS = [(512, k) for k in (512, 1024, 2048, 4096, 8192, 16384, 32768)] + \
        [(rows, prefix + rows) for prefix in (8192, 32768) for rows in (64, 128, 256)]
COLD = '--cold' in sys.argv
ARGS = [a for a in sys.argv[1:] if a != '--cold']
if ARGS:
    CELLS = [tuple(int(x) for x in c.split(':')) for c in ARGS[0].split(',')]


def measure(fn, per_call_estimate):
    calls = max(4, int(0.3 / max(per_call_estimate, 1e-6)))
    runs = []
    for _ in range(3):
        mx.synchronize()
        t = time.perf_counter()
        outs = [fn(i) for i in range(calls)]
        mx.eval(outs)
        mx.synchronize()
        runs.append((time.perf_counter() - t) / calls)
    return statistics.median(runs)


def cell(rows, keys, key):
    per_set = 2 * (32 * rows * 128 + 2 * 8 * keys * 128)
    copies = max(2, -(-(512 << 20) // per_set)) if COLD else 1
    sets = []
    for c in range(copies):
        k1, k2, k3 = mx.random.split(mx.random.fold_in(key, c) if hasattr(mx.random, 'fold_in') else mx.random.key(c), 3)
        q = mx.random.uniform(-1, 1, (1, 32, rows, 128), key=k1).astype(mx.float16)
        k = mx.random.uniform(-1, 1, (1, 8, keys, 128), key=k2).astype(mx.float16)
        v = mx.random.uniform(-1, 1, (1, 8, keys, 128), key=k3).astype(mx.float16)
        mx.eval(q, k, v)
        sets.append((q, k, v))
    scale = 128 ** -0.5
    fn = lambda i=0: mx.fast.scaled_dot_product_attention(*sets[i % copies], scale=scale, mask="causal")
    for _ in range(3):
        mx.eval(fn())
    mx.synchronize()
    t = time.perf_counter(); mx.eval(fn()); mx.synchronize()
    estimate = time.perf_counter() - t
    previous = measure(fn, estimate)
    now, repeats = previous, 1
    while repeats < 8:
        now = measure(fn, estimate)
        repeats += 1
        if abs(now / previous - 1) <= 0.01:
            break
        previous = now
    return dict(rows=rows, keys=keys, us=round(now * 1e6, 1), repeats=repeats, stable=abs(now / previous - 1) <= 0.01, copies=copies)


if __name__ == '__main__':
    print(json.dumps(dict(mlx=mx.__version__, device=str(mx.default_device()), cold=COLD)), flush=True)
    key = mx.random.key(3101)
    for i, (rows, keys) in enumerate(CELLS):
        print(json.dumps(cell(rows, keys, mx.random.fold_in(key, i) if hasattr(mx.random, 'fold_in') else mx.random.key(3101 + i))), flush=True)
