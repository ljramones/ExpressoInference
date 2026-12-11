# Public benchmark harness

One command regenerates every published table from SHA-256-pinned inputs:

```sh
export EXPRESSO_GGUF=/path/to/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf   # see "Inputs" for the download
python3 bench/run.py results/$(date +%Y-%m-%d)
```

It re-executes itself under `caffeinate` and the shared GPU lock (`scripts/with-benchmark-lock.py`). It then:
1. verifies every pinned input;
2. builds the engine against the release bundles pinned in `.github/scripts/install-bundles.sh`, and the llama.cpp oracle from source (`oracle/build.py`);
3. records the machine, OS build, power mode and every input hash in `environment.json`;
4. runs the sections in order (each run is a fresh process, logged in `runs.jsonl`);
5. writes `report.md` and `results.json` with `bench/report.py`.

A full run takes about three and a half hours on the 40-core M4 Max. To publish a record in the repository, use `python3 bench/publish.py OUTPUT bench/results/<date>-<machine>/campaign`. It drops logit dumps and compiled classes, gzips large logs and writes the home directory as `~`; CI's Hygiene check refuses home paths in tracked files. `--sections` picks a subset; `EXPRESSO_BENCH_SUITE` overrides keys of `inputs.json`'s `suite` for trial runs and is recorded in `environment.json`.

## Sections

| Section | What runs | Notes |
|---|---|---|
| `gates` | `scripts/checkpoint.py` at 4K and 32K; the pinned oracle's reference logits at the same positions; tokenizer parity | Engine logits must pass the llama.cpp gates (KL ≤ 0.01, max abs ≤ 1, RMS ≤ 0.15, top-1 within top-5) against the recorded and the source-built references, and equal the frozen engine capture byte for byte |
| `bandwidth` | MLX stream read and copy over 4 GiB (`bench/bandwidth.py`) | Sets the decode floors |
| `sweep` | `bench/BenchRun.java` at 1K–32K | Prompt processing from an empty context, decode cycles from the resident prefix, sampled generation, KV high-water, GPU time per token |
| `repeats` | Two more runs at 4K and 32K | Repeat spread |
| `profile` | One profiled decode cycle at 4K and 32K, default and reproducible tiers | Per-dispatch GPU time against per-kernel floors: the measured cost of exactness |
| `llama.cpp` | `llama-bench` from the source-built oracle, flash attention on | Decode at depth and prompt processing |
| `mlx` | `mlx_lm.benchmark`, single stream at 4K and 32K, and batch 4 at 4K | Pinned `mlx`, `mlx-lm` and model revision |
| `sustained` | Back-to-back runs without idle | The steady thermal state under continuous load |

## Measurement rules

- **Power:** runs are refused unless the Mac is on AC in High Power mode (`pmset` `powermode 2`). Each run records the power source, power mode and thermal state before and after.
- **Validity:** a run is invalid if it exits non-zero, if the Mac slept, if it left AC or High Power, or if a GitHub Actions job on this Mac overlapped the run or its idle. That last check reads the runners' `_diag/Worker_*-utc.log` files, because the GPU lock keeps CI off the GPU but not off the CPU. Invalid runs are listed in the report and excluded from every table.
- **Canary:** every timed engine run ends with one profiled decode cycle, after its timed cycles.
  - **The check:** the report compares each run's canary kernels (`inputs.json` `canary_kernels`: RMS norm, RoPE and decode attention) with the median of runs at the same depth and tier. A deviation above `canary_tolerance` (5%) marks the run invalid; the report lists the reason.
  - **What it catches:** a run whose whole GPU ran slow or fast, which its own timings can't reveal. On 2026-12-09 one 32K run ran every kernel about 50% slow.
  - **Coverage:** a depth with a single run has no canary. With two runs, both fail if they differ by more than twice the tolerance.
  - **Choosing canaries:** they are chosen per experiment, from kernels whose inputs and neighbours the change doesn't touch. The default list suits a run that compares the engine with itself.
    - **Comparing builds:** override `canary_kernels` through `EXPRESSO_BENCH_SUITE`.
    - **A latency-bound kernel next to a changed one is not a canary:** its measured time absorbs effects from the kernels around it. In Phase 2a W1, the same RMS norm kernel measured 6–7% slower beside 0.1.x's GEMVs than beside contract v2's.
- **Cool-down:** cooled runs idle 90 s first; this laptop throttles its GPU by 10–15% within minutes of sustained load. Sustained runs follow each other with no idle, and the report takes their last two.
- **Warm-up:** `BenchRun` compiles the prefill and decode pipelines in an untimed warm-up, as `llama-bench` and `mlx_lm.benchmark` also do: a short prompt before the timed prompt, and one full decode cycle before the timed cycles, which also lets the GPU clock ramp up after the cool-down.
- **Sweep passes:** the depth sweep runs twice, ascending then descending, and the report takes the median per depth. A single run per depth showed transient dips of up to 4%.
- **Host logits:** engine decode returns a full FP32 logit row to the host every step; `llama-bench` and MLX do not.
- **Prefill precision:** the engine runs with FP16-reconstructed prefill passes of 17–512 rows (`direct`; 512-row passes only before Phase 2a decision D6, 2026-12-11, `inputs.json` `prefill_precision`), as the accuracy gates do. The API default, packed prefill, is about 2.4× slower at prompt processing; decode speed is the same.

## Inputs

`bench/inputs.json` pins everything:

- **Model:** Llama 3.1 8B Instruct Q4_K_M, SHA-256 `667b0c19…`, 4,920,738,944 bytes. The weights are not redistributed (Llama 3.1 Community License). Download it by content address:
  ```sh
  curl -L -o Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
    https://registry.ollama.ai/v2/library/llama3.1/blobs/sha256:667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29
  ```
  Or use `ollama pull llama3.1:8b` and the blob in `~/.ollama/models/blobs/`.
- **Tokens:** `bench/fixtures/tokens-4k.csv` and `tokens-32k.csv`, the frozen token ledgers of the accuracy gates. Both are tokenized DynamisGPU documentation (`README.md` and `docs/`); their provenance is in the Step 13 fixture record.
- **llama.cpp:** `oracle/llama-cpp.json` (commit `1579b025`, tag b12977), built from source with Metal; `build-manifest.json` in the oracle directory records the toolchain and every binary's SHA-256.
- **MLX:** `mlx==0.32.5`, `mlx-lm==0.32.2`, `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` at revision `241a666d…`.
- **Reference fixtures:** `EXPRESSO_FIXTURES` (default `~/actions-runner/fixtures/expresso`): `4k/` and `32k/` llama.cpp reference logits, `4k-engine/` and `32k-engine/` frozen engine captures, all listed in its `SHA256SUMS`.

Caches (the Maven repository, the MLX environment and model) live in `EXPRESSO_BENCH_HOME`, default `~/.cache/expresso-bench`.
