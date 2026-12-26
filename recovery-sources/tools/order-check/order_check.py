"""Score each algorithm's C against the exact product of the same FP32 operands (computed in FP64).

Per output element: error in units of u * sum|a||b| (u = 2^-24, the classical summation-error scale; a sequential sum
is bounded by about k of these units, a pairwise or lane tree by about log2 k), error in ulps of the correctly rounded
FP32 result, and the fraction of results that are correctly rounded. With two algorithms named, a paired comparison.
Usage: python order_check.py OPERANDS.gos OUT-DIR ALGORITHM [ALGORITHM...] [--pair A B]
"""
import struct, sys
from pathlib import Path
import numpy as np

def read(path):
    data = Path(path).read_bytes(); assert data[:4] == b'GOS1'
    off = 8; (groups,) = struct.unpack_from('<i', data, 4)
    for _ in range(groups):
        kmax, n, tb = struct.unpack_from('<iii', data, off); off += 12
        B = np.frombuffer(data, '<f4', kmax * n, off).reshape((n, kmax) if tb else (kmax, n)); off += 4 * kmax * n
        (count,) = struct.unpack_from('<i', data, off); off += 4
        for _ in range(count):
            m, k = struct.unpack_from('<ii', data, off); off += 8
            A = np.frombuffer(data, '<f4', m * k, off).reshape(m, k); off += 4 * m * k
            Bk = (B[:, :k].T if tb else B[:k]).astype(np.float64)
            yield A.astype(np.float64), Bk

args = sys.argv[1:]
pair = None
if '--pair' in args:
    i = args.index('--pair'); pair = args[i + 1:i + 3]; args = args[:i]
gos, outdir, names = args[0], Path(args[1]), args[2:]
exact, scale = [], []
for A, B in read(gos):
    # einsum, not @: numpy's Accelerate matmul raises spurious FP warnings here; FP64 sums of FP32 products are exact
    # to far below the FP32 error scale either way.
    exact.append(np.einsum('ik,kj->ij', A, B).ravel()); scale.append(np.einsum('ik,kj->ij', np.abs(A), np.abs(B)).ravel())
exact, scale = np.concatenate(exact), np.concatenate(scale)
rounded = exact.astype(np.float32)
ulp = np.spacing(np.abs(rounded)).astype(np.float64)
u = 2.0 ** -24
print(f'{len(exact):,} output elements')
print('| Algorithm | error / (u·Σ|a||b|): mean | p99 | max | ulps vs correctly rounded: mean | max | correctly rounded |')
print('|---|---:|---:|---:|---:|---:|---:|')
errors = {}
for name in names:
    c = np.fromfile(outdir / f'{name}.f32', '<f4').astype(np.float64)
    assert c.shape == exact.shape, (name, c.shape, exact.shape)
    err = np.abs(c - exact); errors[name] = err
    norm = err / (u * scale)
    ulps = np.abs(c - rounded) / ulp
    print(f'| {name} | {norm.mean():.3f} | {np.percentile(norm, 99):.3f} | {norm.max():.3f} | {ulps.mean():.3f} | {ulps.max():.0f} | {100 * (c == rounded).mean():.1f}% |')
if pair:
    a, b = errors[pair[0]], errors[pair[1]]
    print(f'\nPaired, per element: {pair[0]} closer {100 * (a < b).mean():.1f}%, tie {100 * (a == b).mean():.1f}%, '
          f'{pair[1]} closer {100 * (a > b).mean():.1f}%; RMS error ratio {pair[0]}/{pair[1]} = {np.sqrt((a**2).mean() / (b**2).mean()):.3f}')
