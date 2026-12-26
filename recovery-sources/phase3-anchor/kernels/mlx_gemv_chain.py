"""MLX 4-bit GEMV as a dependent chain (Larry's review, 2026-12-10): each call's output feeds the next, so MLX cannot
overlap calls; this settles whether the ~495 GB/s of mlx_gemv.py (independent back-to-back calls) is per-call speed.
  ~/.cache/expresso-bench/mlx-venv/bin/python -I mlx_gemv_chain.py OUT.jsonl [--cold-bytes N]
Chains (x fp16, mx.quantized_matmul, group 64, 4 bits; weights ~ N(0, 1/k) so activations stay bounded):
  square: x(4096) -> W(4096x4096) x -> ... (the 4096x4096 GEMV directly);
  pair:   x(4096) -> up(14336x4096) -> down(4096x14336) -> ... (per pair; both shapes' bytes counted).
Cold: the calls cycle through distinct weight copies totalling >= cold_bytes (default 256 MiB), so no call finds its
weights cached. A measurement builds a chain of C calls (C so it takes >= 0.3 s and covers whole cycles of the copies)
and evaluates it in one go. Warm-up rule: repeat until two consecutive measurements agree within 1% (at most 8); the
result is the mean of the last two. Bytes per call = packed weight + scales + biases = 0.5625 * m * k.
"""
import json
import math
import sys
import time

import mlx.core as mx

GROUP, BITS = 64, 4
MIN_SECONDS = 0.3
MAX_MEASUREMENTS = 8
TOLERANCE = 0.01


def make(m, k):
    w = (mx.random.normal((m, k)) * (1.0 / math.sqrt(k))).astype(mx.float16)
    wq, scales, biases = mx.quantize(w, group_size=GROUP, bits=BITS)
    mx.eval(wq, scales, biases)
    return wq, scales, biases


def nbytes(q):
    return q[0].nbytes + q[1].nbytes + q[2].nbytes


def chain(x, stages, calls):
    """calls steps through `stages` (a list of weight tuples, cycled); returns seconds per step."""
    y = x
    for i in range(calls):
        wq, s, b = stages[i % len(stages)]
        y = mx.quantized_matmul(y, wq, s, b, transpose=True, group_size=GROUP, bits=BITS)
    mx.synchronize()
    t = time.perf_counter()
    mx.eval(y)
    mx.synchronize()
    return (time.perf_counter() - t) / calls


def measure(name, x, stages, step_bytes, cold_bytes):
    pilot = chain(x, stages, max(64, len(stages)))
    calls = max(len(stages), math.ceil(MIN_SECONDS / pilot))
    calls = math.ceil(calls / len(stages)) * len(stages)
    samples, settled = [], False
    while len(samples) < MAX_MEASUREMENTS:
        samples.append(chain(x, stages, calls))
        if len(samples) >= 2 and abs(samples[-1] - samples[-2]) / ((samples[-1] + samples[-2]) / 2) <= TOLERANCE:
            settled = True
            break
    us = (samples[-1] + samples[-2]) / 2 * 1e6 if len(samples) >= 2 else samples[-1] * 1e6
    return dict(engine="mlx", chain=name, mode="cold", step_bytes=step_bytes, copies=len(stages), calls_per_measurement=calls,
                measurements=len(samples), settled=settled, us_per_step=us, gb_s=step_bytes / us / 1e3,
                samples_us=[round(s * 1e6, 3) for s in samples], mlx=mx.__version__, device=mx.device_info().get("device_name"))


def main():
    out = sys.argv[1]
    cold_bytes = 256 << 20
    if "--cold-bytes" in sys.argv:
        cold_bytes = int(sys.argv[sys.argv.index("--cold-bytes") + 1])
    mx.random.seed(0)
    results = []
    # square: 4096 x 4096, copies cycled
    first = make(4096, 4096)
    n = max(1, math.ceil(cold_bytes / nbytes(first)))
    stages = [first] + [make(4096, 4096) for _ in range(n - 1)]
    x = mx.random.normal((1, 4096)).astype(mx.float16)
    results.append(measure("square 4096x4096", x, stages, nbytes(first), cold_bytes))
    del stages
    # pair: up (14336 x 4096) then down (4096 x 14336), pairs cycled
    up, down = make(14336, 4096), make(4096, 14336)
    pair_bytes = nbytes(up) + nbytes(down)
    n = max(1, math.ceil(cold_bytes / pair_bytes))
    pairs = [(up, down)] + [(make(14336, 4096), make(4096, 14336)) for _ in range(n - 1)]
    stages = [w for p in pairs for w in p]
    r = measure("pair up 14336x4096 + down 4096x14336", x, stages, pair_bytes / 2, cold_bytes)
    r["note"] = "us_per_step is per GEMV (half a pair); step_bytes is the mean of the two shapes' bytes"
    results.append(r)
    with open(out, "a") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
            print(f"mlx chain {r['chain']}: {r['us_per_step']:.2f} us/call {r['gb_s']:.1f} GB/s "
                  f"({r['copies']} weights cycled, {r['measurements']} measurements, settled={r['settled']})", flush=True)


if __name__ == "__main__":
    main()
