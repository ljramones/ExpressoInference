"""MLX 4-bit GEMV timing (mx.quantized_matmul, group 64, MLX's own packed + scales + biases layout).

  ~/.cache/expresso-bench/mlx-venv/bin/python -I mlx_gemv.py OUT.jsonl [--modes warm,cold] [--cold-bytes N]

Shapes: single-row decode (--rows R[,R...]: x of R rows), (m, k) = (4096, 4096), (14336, 4096), (4096, 14336); x is (1, k) fp16,
weights are mx.quantize(random fp16 (m, k), group_size=64, bits=4).
Bytes per call = MLX's packed weight + scales + biases = m*k/2 + 2 * (m*k/64) * 2 B = 0.5625 * m * k
(the same 4.5 bits per weight as Q4_K; x and the output row are not counted).
Modes: warm = the same weights every call; cold = ceil(cold_bytes / bytes) distinct copies cycled
(default 256 MiB, no call finds its weights cached).
A measurement queues C calls back to back (C chosen so a measurement takes >= 0.3 s, at least one
full cycle of the copies) and evaluates them in one go; MLX may overlap independent calls, so this
is "back-to-back independent calls", as MLX would run independent projections.
Warm-up rule: measurements repeat until two consecutive agree within 1% (at most 8); the result is
the mean of the last two, with the count, whether it settled, and the spread over all measurements.
"""
import json
import math
import sys
import time

import mlx.core as mx

SHAPES = [(4096, 4096), (14336, 4096), (4096, 14336)]
GROUP, BITS = 64, 4
MIN_SECONDS = 0.3
MAX_MEASUREMENTS = 8
TOLERANCE = 0.01


def make(m, k):
    w = mx.random.normal((m, k)).astype(mx.float16)
    wq, scales, biases = mx.quantize(w, group_size=GROUP, bits=BITS)
    mx.eval(wq, scales, biases)
    return wq, scales, biases


def measure(x, copies, calls):
    outs = []
    for i in range(calls):
        wq, s, b = copies[i % len(copies)]
        outs.append(mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=GROUP, bits=BITS))
    mx.synchronize()
    t = time.perf_counter()
    mx.eval(outs)
    mx.synchronize()
    return (time.perf_counter() - t) / calls


def run(m, k, mode, cold_bytes, rows=1):
    x = mx.random.normal((rows, k)).astype(mx.float16)
    first = make(m, k)
    nbytes = first[0].nbytes + first[1].nbytes + first[2].nbytes
    n_copies = 1 if mode == "warm" else max(1, math.ceil(cold_bytes / nbytes))
    copies = [first] + [make(m, k) for _ in range(n_copies - 1)]
    pilot = measure(x, copies, max(64, n_copies))
    calls = max(n_copies, math.ceil(MIN_SECONDS / pilot))
    calls = math.ceil(calls / n_copies) * n_copies
    samples, settled = [], False
    while len(samples) < MAX_MEASUREMENTS:
        samples.append(measure(x, copies, calls))
        if len(samples) >= 2 and abs(samples[-1] - samples[-2]) / ((samples[-1] + samples[-2]) / 2) <= TOLERANCE:
            settled = True
            break
    us = (samples[-1] + samples[-2]) / 2 * 1e6 if len(samples) >= 2 else samples[-1] * 1e6
    spread = (max(samples) - min(samples)) / sorted(samples)[len(samples) // 2] * 100
    return dict(engine="mlx", mode=mode, m=m, k=k, rows=rows, type="mlx-affine-4bit-g64", bytes=nbytes, copies=n_copies,
                calls_per_measurement=calls, seconds_per_measurement=round(samples[-1] * calls, 3),
                measurements=len(samples), settled=settled, us=us, gb_s=nbytes / us / 1e3,
                samples_us=[round(s * 1e6, 3) for s in samples], spread_pct=round(spread, 2),
                mlx=mx.__version__, device=mx.device_info().get("device_name"))


def main():
    out = sys.argv[1]
    modes = ["warm", "cold"]
    cold_bytes = 256 << 20
    if "--modes" in sys.argv:
        modes = sys.argv[sys.argv.index("--modes") + 1].split(",")
    if "--cold-bytes" in sys.argv:
        cold_bytes = int(sys.argv[sys.argv.index("--cold-bytes") + 1])
    rows_list = [1]
    if "--rows" in sys.argv:   # x of R rows (Larry's cliff-check review, 2026-12-10: 4 and 8)
        rows_list = [int(v) for v in sys.argv[sys.argv.index("--rows") + 1].split(",")]
    mx.random.seed(0)
    with open(out, "a") as f:
        for mode in modes:
            for m, k in SHAPES:
              for rows in rows_list:
                r = run(m, k, mode, cold_bytes, rows)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"mlx {mode:4s} rows={rows} m={m:5d} k={k:5d} {r['bytes'] / 1e6:5.1f} MB x{r['copies']:3d}: {r['us']:8.2f} us "
                      f"{r['gb_s']:6.1f} GB/s ({r['measurements']} measurements, settled={r['settled']}, "
                      f"spread {r['spread_pct']}%, {r['calls_per_measurement']} calls/measurement)", flush=True)


if __name__ == "__main__":
    main()
