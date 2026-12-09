"""GPU stream bandwidth with MLX over 4 GiB arrays: read (sum) and copy (read + write). Medians of 12 timed repeats."""
import statistics
import time

import mlx.core as mx

n = 1 << 30  # 1 Gi float32 values = 4 GiB
x = mx.random.uniform(shape=(n,), dtype=mx.float32)
mx.eval(x)


def timed(fn, reps=12):
    fn()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times), min(times)


read_median, read_best = timed(lambda: mx.eval(mx.sum(x)))
copy_median, copy_best = timed(lambda: mx.eval(x * 1.0001))
b = n * 4
print(f"device: {mx.device_info().get('device_name', 'metal')}")
print(f"read_gb_s_median {b / read_median / 1e9:.1f}")
print(f"read_gb_s_best {b / read_best / 1e9:.1f}")
print(f"copy_gb_s_median {2 * b / copy_median / 1e9:.1f}")
print(f"copy_gb_s_best {2 * b / copy_best / 1e9:.1f}")
