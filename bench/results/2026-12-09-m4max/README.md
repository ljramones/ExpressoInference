# Phase 1 baseline: Apple M4 Max, 2026-12-09

`campaign/` is the record of one full `python3 bench/run.py` at `4a31202` (main after #4), from 00:52 to 03:26 EST. `campaign/report.md` holds every table. The record is unchanged except that:
- logit dumps (`*.f32`) and compiled example classes were dropped;
- the two oracle stderr logs were gzipped;
- the home directory is written as `~`.

`diagnostics/` holds two follow-up experiments on 32K run-to-run variation. They were run straight after the campaign with the same JAR and runtime.

**Machine and conditions:**
- Mac16,5: M4 Max, 40-core GPU, 128 GiB;
- macOS 27.0.1 (26A434), JDK 25.0.4;
- AC power, High Power mode (`powermode 2`), on every run.

All 52 runs are valid: none slept, none left AC or High Power. The runners' `_diag` logs show no GitHub Actions job on this Mac between 00:51 and 04:45. `bench/run.py` now checks this for every run.

**Inputs:** see `bench/README.md`. The model is SHA-256 `667b0c19…`, downloaded by content address. llama.cpp is `1579b025` (b12977), built from source. MLX is 0.32.5 with mlx-lm 0.32.2.

## Headline

Decode and prompt processing are in tok/s. "Floor %" divides each engine's bytes per token by the measured 498.7 GB/s read bandwidth. Our decode also returns a full FP32 logit row to the host on every step; llama-bench and MLX do not.

| Engine | Depth | Decode | Floor % | Prompt | Decode, sustained |
|---|---:|---:|---:|---:|---:|
| ExpressoInference | 4,096 | 61.5 | 63.6 | 687.0 | 61.1 |
| llama.cpp b12977 | 4,096 | 78.4 | 81.2 | 807.2 | 78.3 |
| MLX 4-bit | 4,096 | 88.9 | 85.0 | 887.8 | — |
| ExpressoInference | 32,768 | 38.0 | 68.0 | 381.6 | 39.2 |
| llama.cpp b12977 | 32,768 | 47.3 | 84.6 | 392.1 | 47.0 |
| MLX 4-bit | 32,768 | 49.8 | 85.1 | 533.4 | — |

At 4K we reach 78% of llama.cpp's decode rate and 69% of MLX's; at 32K, 80% and 76%. Where our time goes, from `campaign/report.md`:
- **At 4K,** the three large weight products run at 71–99% of their bandwidth floor. The rest is attention decode (46% of floor), the K/V projection (37%), and about 1.7 ms of latency-bound norms, rope, KV writes and combine.
- **At 32K,** attention decode alone takes 11.5 ms per token, against an 8.6 ms floor.
- **Host time** is 1.2–1.3 ms per token at every depth.

## Phase 1 exit gate

| Criterion | Result | Evidence |
|---|---|---|
| One command regenerates every table from SHA-256-pinned inputs in High Power, with metadata | **pass** | `campaign/environment.json`, `campaign/runs.jsonl` |
| Cooled decode varies ≤ 1% across repeats | **4K pass, 32K fail** | 4K: 0.81% over 4 runs; 0.3% in the diagnostics. 32K: 5.92% over 4 runs. See below. |
| Decode at every depth from 1K to 32K within 2% of a smooth fit | **fail** | Three depths miss: 28K +2.97%, 24K +2.19% and 32K −2.16% (24K and 28K are each the median of 2 runs). The other nine depths are within 1.72%. |
| 4K and 32K outputs byte-identical to the frozen capture | **pass** | `campaign/gates/001-*`, `003-*` |
| Tokenizer parity and every llama.cpp gate pass against the source-built llama.cpp | **pass** | Worst KL 0.000261 at 4K. Source-built and recorded references agree exactly. Tokenizer: 2,660 encode and 5,320 decode comparisons. |
| `Q4-FP16-LONG` closed in NNJava, both tier gates in CI | **pass** | NNJava #15; CI job `q4-fp16-long` |

## Long-context run-to-run variation

Both timing misses come from one effect (the 24K–32K fit residuals swing with the same per-process spread): at 32K, some fresh processes run slower than others, and each process keeps its speed for its whole life. Tonight's 29 processes at 32,768 (`diagnostics/`, plus the campaign's 32K runs):

| Condition | Processes | Median decode | GPU ms/token | Spread |
|---|---:|---:|---|---:|
| Cooled (90 s idle first) | 22 | 38.09 tok/s | 18 between 24.53 and 25.30; 4 between 25.85 and 26.69 | 7.8% (2.9% without the four) |
| Back to back | 7 | 38.78 tok/s | 24.23–24.51 | 1.1% |

What the diagnostics establish:
- **Not drift inside a run.** A slow process is slow in every one of its four decode cycles.
- **Not the previous workload.** In `diagnostics/order-32k`, the 32K runs were measured in ABBA order, half after a 4K run and half after a 32K run. Medians: 37.99 tok/s after 4K, 38.09 after 32K. A slow process also appeared in the other group (run 05).
- **Not power, sleep or CI.** All runs were on AC in High Power, with no sleep events and no CI jobs.
- **Not 4K.** At 4K every condition stays within 0.8%.
- **Cooled is slower than back to back** at 32K: 38.09 vs 38.78 tok/s median. This is the opposite of thermal throttling.
- **One profiled pair** (`campaign/profile/037-*` against the 32K profile of an earlier, unpublished campaign with the same engine source): the same per-dispatch times in isolation (attention 11,619 vs 11,618 µs), but 26.5 vs 24.5 ms for the unprofiled step. The difference is in how dispatches overlap, not in kernel speed. This is a single observation.

The cause is not identified. It grows with context, so the 4 GB KV pool is the first suspect: its physical placement, or the memory fabric's power state when long-context decode starts. Phase 2 rewrites both KV allocation (on-demand segments) and attention decode.
