"""Phase 2a W3 item 4 (a), hypothesis check (Larry, 2026-12-10): is MLX's throughput falloff at long keys a K/V cache-
capacity effect? Stock mx.fast.scaled_dot_product_attention, a 512-row causal chunk, 32 query heads, D = 128, FP16,
n_kv_heads in {2, 4, 8, 16, 32} (GQA factor 16 .. 1), keys from 4K to 32K. A cache-capacity cause predicts that the key
count where throughput starts falling shrinks as n_kv_heads grows (knee keys x n_kv_heads roughly constant).

Timing as mlx_prefill_anchor.py (independent calls queued back to back, >= 0.3 s, mean per call, median of 3; repeated
until two consecutive measurements agree within 1%, at most 8). One JSON line per cell; TFLOPS on causal work
(4 * D * 32 per attended query-key pair). Run with the pinned MLX venv, under the GPU lock.
"""
import json
import statistics
import sys
import time

import mlx.core as mx

KV_HEADS = (2, 4, 8, 16, 32)
KEYS = (4096, 6144, 8192, 12288, 16384, 24576, 32768)
ROWS, HQ, D = 512, 32, 128


def measure(fn, estimate):
    calls = max(4, int(0.3 / max(estimate, 1e-6)))
    runs = []
    for _ in range(3):
        mx.synchronize()
        t = time.perf_counter()
        mx.eval([fn() for _ in range(calls)])
        mx.synchronize()
        runs.append((time.perf_counter() - t) / calls)
    return statistics.median(runs)


def cell(kv_heads, keys, key):
    k1, k2, k3 = mx.random.split(key, 3)
    q = mx.random.uniform(-1, 1, (1, HQ, ROWS, D), key=k1).astype(mx.float16)
    k = mx.random.uniform(-1, 1, (1, kv_heads, keys, D), key=k2).astype(mx.float16)
    v = mx.random.uniform(-1, 1, (1, kv_heads, keys, D), key=k3).astype(mx.float16)
    mx.eval(q, k, v)
    fn = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask="causal")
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
    pairs = ROWS * (keys - ROWS) + ROWS * (ROWS + 1) // 2
    return dict(kv_heads=kv_heads, keys=keys, us=round(now * 1e6, 1), tflops=round(pairs * 4 * D * HQ / now / 1e12, 2),
                kv_bytes=2 * 2 * kv_heads * keys * D, repeats=repeats, stable=abs(now / previous - 1) <= 0.01)


if __name__ == '__main__':
    import random
    print(json.dumps(dict(mlx=mx.__version__, device=str(mx.default_device()))), flush=True)
    passes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    order = [(kv, keys) for kv in KV_HEADS for keys in KEYS]
    i = 0
    for p in range(passes):
        random.Random(3301 + p).shuffle(order)   # shuffled order, so drift doesn't line up with n_kv_heads or keys
        for n, (kv, keys) in enumerate(order):
            if n % 6 == 0:   # the drift reference: 8 KV heads, 4K keys
                print(json.dumps(dict(cell(8, 4096, mx.random.key(9999)), reference=True, pass_=p)), flush=True)
            print(json.dumps(dict(cell(kv, keys, mx.random.key(3301 + i)), pass_=p)), flush=True)
            i += 1
