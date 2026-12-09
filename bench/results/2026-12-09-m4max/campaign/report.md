# ExpressoInference benchmark report

Machine: Apple M4 Max (40-core GPU), 128 GiB, macOS 27.0.1 (26A434), openjdk version "25.0.4" 2026-07-21 LTS. Power: Now drawing from 'AC Power', powermode 2.
Engine revision `4a3120230863`, JAR SHA-256 `21ff57a741cec532…`. llama.cpp `1579b0254527` (b12977), built from source. Checkpoint SHA-256 `667b0c1932bc6ffc…`. Started 2026-12-09T00:52:19-0500, finished 2026-12-09T03:26:04-0500.

## Machine lines

- Stream read bandwidth (MLX, 4 GiB): **498.7 GB/s** median.
- Bytes per decode token: weights **4.617 GB** (all tensors except the gathered embedding), plus KV **131,072 B** per token of context.
- Decode floor = (weights + KV at the mean decode position) / read bandwidth.

## Gates

| Gate | Pass | Detail |
|---|---|---|
| checkpoint-4k | yes | 9 positions; llama.cpp gates pass; byte-identical to the frozen capture: yes |
| oracle-reference-4k | yes | 9 positions; engine within the llama.cpp gates against the source-built reference: yes (worst KL 0.000261); source-built vs recorded reference: max KL 0.000000 |
| checkpoint-32k | yes | 5 positions; llama.cpp gates pass; byte-identical to the frozen capture: yes |
| oracle-reference-32k | yes | 5 positions; engine within the llama.cpp gates against the source-built reference: yes (worst KL 0.000000); source-built vs recorded reference: max KL 0.000000 |
| tokenizer-parity | yes | 2660 encode and 5320 decode comparisons, 128256 token pieces in both modes, EOG [128001, 128008, 128009]; character classes 1564 transitions; oracle output identical to the frozen receipt |

## Engine by depth (cooled)

Median over runs at each depth. Fit: 14.591 ms + 0.3747 µs × depth; the residual is each depth's distance from it.

| Depth | Runs | Prompt tok/s | Time to first token s | Decode tok/s | ms/token | GPU ms/token | Host ms/token | Floor % | Fit residual | p50 / p95 inter-token ms | KV high-water MiB | Peak footprint GB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1,024 | 2 | 735.8 | 1.39 | 66.6 | 15.01 | 13.78 | 1.23 | 63.6 | +0.26% | 15.60 / 16.40 | 144 | 7.61 |
| 2,048 | 2 | 720.2 | 2.84 | 65.7 | 15.23 | 13.99 | 1.24 | 64.4 | -0.82% | 16.05 / 16.65 | 272 | 7.74 |
| 3,072 | 2 | 703.7 | 4.37 | 64.4 | 15.52 | 14.23 | 1.29 | 65.0 | -1.41% | 16.38 / 16.94 | 400 | 7.87 |
| 4,096 | 4 | 687.0 | 5.96 | 61.5 | 16.26 | 15.02 | 1.25 | 63.6 | +0.86% | 17.09 / 17.72 | 528 | 8.01 |
| 6,144 | 2 | 653.2 | 9.41 | 59.7 | 16.75 | 15.45 | 1.30 | 65.0 | -0.87% | 17.61 / 18.13 | 784 | 8.28 |
| 8,192 | 2 | 622.4 | 13.16 | 56.5 | 17.71 | 16.42 | 1.29 | 64.5 | +0.28% | 18.90 / 19.25 | 1,040 | 8.49 |
| 12,288 | 2 | 564.6 | 21.77 | 51.7 | 19.33 | 18.04 | 1.28 | 64.7 | +0.67% | 20.62 / 20.91 | 1,552 | 9.10 |
| 16,384 | 2 | 514.1 | 31.87 | 48.5 | 20.63 | 19.38 | 1.25 | 65.8 | -0.46% | 21.85 / 22.23 | 2,064 | 9.63 |
| 24,576 | 2 | 433.5 | 56.69 | 41.1 | 24.32 | 23.06 | 1.26 | 64.7 | +2.19% | 25.18 / 25.84 | 3,088 | 10.71 |
| 28,672 | 2 | 406.1 | 70.60 | 38.3 | 26.09 | 24.82 | 1.26 | 64.4 | +2.97% | 26.22 / 26.89 | 3,600 | 11.26 |
| 31,872 | 2 | 385.7 | 82.64 | 38.3 | 26.08 | 24.80 | 1.28 | 67.7 | -1.72% | 26.77 / 27.25 | 4,000 | 11.67 |
| 32,768 | 4 | 381.6 | 85.87 | 38.0 | 26.29 | 25.02 | 1.27 | 68.0 | -2.16% | 26.82 / 27.30 | 4,112 | 11.79 |

- Repeat spread (max − min over median decode): 1,024: 0.13%, 2,048: 0.51%, 3,072: 0.42%, 4,096: 0.81%, 6,144: 0.06%, 8,192: 0.02%, 12,288: 0.27%, 16,384: 0.32%, 24,576: 1.15%, 28,672: 1.31%, 31,872: 0.00%, 32,768: 5.92% → gate ≤ 1%: **FAIL**
- Largest fit residual: 2.97% → gate ≤ 2%: **FAIL**

## External comparison

Cooled unless marked sustained. Decode and prompt in tok/s. Floor % normalizes each engine by the bytes its format reads per token. Our decode includes returning a full FP32 logit row to the host each step; llama-bench and MLX do not.

| Engine | Depth | Decode | Floor % | Prompt | Decode, sustained |
|---|---:|---:|---:|---:|---:|
| ExpressoInference | 4,096 | 61.5 | 63.6 | 687.0 | 61.1 |
| llama.cpp | 4,096 | 78.4 | 81.2 | 807.2 | 78.3 |
| MLX 4-bit | 4,096 | 88.9 | 85.0 | 887.8 | — |
| ExpressoInference | 32,768 | 38.0 | 68.0 | 381.6 | 39.2 |
| llama.cpp | 32,768 | 47.3 | 84.6 | 392.1 | 47.0 |
| MLX 4-bit | 32,768 | 49.8 | 85.1 | 533.4 | — |

MLX at batch 4, 4,096 context: 207.9 tok/s aggregate (52.0 per stream).

## Per-kernel time and floor

Per-dispatch GPU times from a profiled decode cycle (each dispatch in its own encoder), scaled so they sum to the unprofiled GPU time per token. Weights stream from memory each step (4.6 GB per token, far beyond the 36 MB system cache), so these are cold reads. Floor = bytes / read bandwidth; norms, rope, KV writes and the attention combine are latency-bound.

**default tier, depth 4,096** (unprofiled GPU 14.99 ms/token, decode 60.6 tok/s)

| Dispatch label | µs/token (scaled) | Floor µs | Share of floor |
|---|---:|---:|---:|
| qgemm.skinny.q#k.fused-up-gate | 4,288 | 4,239 | 98.8% |
| qgemm.skinny | 2,925 | 2,075 | 71.0% |
| qgemm.skinny.q#k.down | 2,805 | 2,605 | 92.9% |
| attention.decode.exact# | 2,359 | 1,093 | 46.4% |
| norm.rms | 1,019 | 0 | — |
| qgemm.skinny.q#k.kv | 906 | 337 | 37.3% |
| attention.combine | 322 | 0 | — |
| rope | 235 | 0 | — |
| kv.write | 135 | 0 | — |

**default tier, depth 32,768** (unprofiled GPU 26.51 ms/token, decode 35.8 tok/s)

| Dispatch label | µs/token (scaled) | Floor µs | Share of floor |
|---|---:|---:|---:|
| attention.decode.exact# | 11,535 | 8,629 | 74.8% |
| qgemm.skinny.q#k.fused-up-gate | 4,739 | 4,239 | 89.4% |
| qgemm.skinny | 3,563 | 2,075 | 58.2% |
| qgemm.skinny.q#k.down | 3,023 | 2,605 | 86.2% |
| qgemm.skinny.q#k.kv | 1,429 | 337 | 23.6% |
| norm.rms | 1,122 | 0 | — |
| attention.combine | 641 | 0 | — |
| rope | 305 | 0 | — |
| kv.write | 151 | 0 | — |

**reproducible tier, depth 4,096** (unprofiled GPU 234.57 ms/token, decode 4.2 tok/s)

| Dispatch label | µs/token (scaled) | Floor µs | Share of floor |
|---|---:|---:|---:|
| qgemm.tiled | 230,296 | 9,257 | 4.0% |
| attention.decode | 2,643 | 1,093 | 41.4% |
| norm.rms | 883 | 0 | — |
| attention.combine | 343 | 0 | — |
| rope | 270 | 0 | — |
| kv.write | 135 | 0 | — |

**reproducible tier, depth 32,768** (unprofiled GPU 244.43 ms/token, decode 4.1 tok/s)

| Dispatch label | µs/token (scaled) | Floor µs | Share of floor |
|---|---:|---:|---:|
| qgemm.tiled | 231,075 | 9,257 | 4.0% |
| attention.decode | 11,572 | 8,629 | 74.6% |
| norm.rms | 830 | 0 | — |
| attention.combine | 566 | 0 | — |
| rope | 257 | 0 | — |
| kv.write | 130 | 0 | — |

