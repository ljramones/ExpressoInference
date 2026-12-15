# Benchmarking method

This page tells how ExpressoInference measures speed: on the GPU, on the host CPU, in memory, and with JDK Flight Recorder (JFR). It gives the method as the project uses it up to the Phase 3 gate (2026-12-15), not an ideal method. If a value is not in the records, this page says "not recorded". If two records disagree, this page gives both.

All figures come from one machine: an Apple M4 Max with a 40-core GPU and 128 GB of memory. The model is Llama 3.1 8B Instruct, Q4_K_M GGUF (SHA-256 `667b0c19…`). The [research log](research-log.md) holds the findings behind most of the rules on this page.

**Where the tools are.**
- The public harness is in `bench/` ([bench/README.md](../bench/README.md)). The GPU lock is in `scripts/`.
- The Phase 3 drivers, judges and probes are in the maintainer's local work area. They are not yet in this repository. This page names them by their role, for example "the qualification driver" or "the ladder harness".
- Some engine features on this page are on Phase 3 branches and not yet on `main`: decode pipelining, the per-step GPU time of `generate()`, eager pipeline creation and the metrics slice. The text says so where it uses them.

## 1. Principles

1. **Bits first.** A speed change must pass the bits gate before any timing.
   - The gate runs the engine against the four frozen logit captures: 4K and 32K, in default mode and in fast exact mode.
   - All 28 logit files (9 + 5 + 9 + 5 positions) must be byte-identical to the captures. A missing file is a failure, not a difference.
   - A fast route that the engine refuses falls back to a bit-identical generic kernel. The bits gate cannot see that. Thus a route check follows the bits gate (section 3.6).
2. **Measure what the gate measures.** The decision metric is the gate's metric, on the gate's path.
   - The qualification measures decode straight after the prefill, in a fresh process, with no warm-up, as an application request runs.
   - A ladder measures `generate()` after a warm-up cycle. Ladders rank changes. Only the qualification judges a tier.
   - A projection is never evidence for a tier.
   - A per-dispatch profile finds candidates. An unprofiled A/B ranks and accepts them.
3. **Register the decision rule before the data.** Write the rule, its thresholds and its time (to the minute) before the first measured run. Section 8.2 lists examples. If a criterion changes after the data, write the result as "not met as specified; explained by …", never as a pass.
4. **Judges fail closed.** Any missing, failed or unparsed input is a failure, never a pass.
   - A `pgrep` exit other than 0 or 1 is an error, not "no CI job". An unreadable power log counts as a sleep event. An unknown display state counts as "display on".
   - A judge that cannot find an input file stops with `MISSING INPUT` (the qualification summary exits 2).
   - Judge each result from its own output: test counts, completion markers, verdict lines. Never judge from a driver's exit line.
   - A driver captures each exit status before any other command (`cmd; rc=$?`). The form `cmd; echo "$(date) exit $?"` logs the status of `date`, not of `cmd`.
   - Write safety guards in Python. Do not gate an action on `! grep`: a regex error makes such a guard pass.
5. **One GPU job at a time.** Every GPU process takes the shared benchmark lock (section 2.2).
6. **Untimed work never mixes with timed work.**
   - Timing runs only inside a declared timing window (section 2.3).
   - Untimed GPU work (bits gates, route checks, JFR recordings, correctness tests) runs only between windows.
   - During a window, do only editing and reading. Do not build. Do not run tests, unit tests included.
   - Reason: in the Phase 2b overnight run, background CPU load moved the GPU's performance state by −4% to +2% per run. A/B interleaving does not cancel bursty load.

The bits gate and the route check are the precondition of every timed run:

```mermaid
flowchart LR
    A["Candidate build"] --> B["Freeze it as an arm (jar and shader manifest hashes)"]
    B --> C["Bits gate: four frozen captures"]
    C -->|fail| X["No timing"]
    C -->|pass| D["Bits record: 28 of 28 files byte-identical, tied to the arm"]
    D --> E["Route check: route state and dispatch labels per step"]
    E -->|fail| X
    E -->|pass| F["Timing window"]
```

Read it from left to right: a build reaches a timing window only after both checks pass on that exact frozen build.

## 2. The machine and its state

### 2.1 Hardware and fixed settings

| Item | Value | Source |
|---|---|---|
| Machine | Apple M4 Max, 40-core GPU, 128 GB unified memory | Every run's environment record |
| Theoretical peak memory bandwidth | 546 GB/s | Research log, 2026-12-14 |
| Stream read reference (the floor) | 498.7 GB/s | Phase 1, `bench/bandwidth.py` (section 5.2) |
| Measured peak read | 525.7 GB/s | Phase 3 read probes (section 5.2) |
| System cache | 36 MB | The text of `bench/report.py` |
| Power | AC, High Power mode (`pmset` `powermode 2`) | `bench/run.py` refuses a run otherwise |
| Idle sleep on AC | Off since 2026-12-13 | Every job still holds a wake assertion (section 2.3) |
| Background load | Automatic App Store updates off. The lock screen and the wallpaper are a still image: no Aerial, no screen saver. Since 2026-12-13 10:18 | Ladder and qualification environment notes |
| OS version and build | Recorded per campaign (`sw_vers`) | Section 2.6 |

### 2.2 The GPU lock and CI

**The lock.** `scripts/with-benchmark-lock.py` runs a command under an exclusive advisory lock (`scripts/benchmark_lock.py`) on one shared lock file. It passes the lock's descriptor to the command (`DYNAMISGPU_BENCHMARK_LOCK_FD`), so the command holds the lock until it exits.
- DynamisGPU and NNJava benchmarks use the same lock.
- This repository's CI Apple job runs its GPU steps (`mvn verify`, the logit gates) under the lock.
- Barista's hardware runs on this Mac take the same lock and never run during a timing window.
- `bench/run.py` executes itself again under `caffeinate` and the lock. The qualification and ladder drivers take the lock once per process.

**The lock keeps CI off the GPU, not off the CPU.** On 2026-12-08, two runs that overlapped CI builds decoded at 25.6 and 27.6 tok/s. The same build without overlap decoded at 31.7–32.7 tok/s. Also, not every CI GPU step in every repository takes the lock.

**Rule (2026-12-14 12:40): no local GPU work while CI's GPU jobs run on this Mac.** Wait until no runner worker process is present (the system `pgrep -f 'bin/Runner[.]Worker'` finds nothing). Reason: a local check that held the GPU made a DynamisMLKernels Metal validation job run 30 minutes, and CI cancelled it. That job usually takes about 14 minutes.

**The GPU-step guard** (a small driver, not in this repository) runs one untimed GPU step under these rules:
1. It waits until no CI worker runs and no timing-window marker exists.
2. It takes the lock, then checks both conditions again.
3. If either condition appeared while it waited for the lock, it releases the lock and waits again. Thus it never holds the lock while CI waits.
4. A `pgrep` error stops the step with exit 2.

### 2.3 Declared timing windows

Every timing campaign runs inside a declared timing window. Four drivers open windows: the ladder window driver, the qualification window driver, the state-probe window driver and the standalone-window driver (a queue of probe items). They share this protocol:

```mermaid
flowchart TD
    A["Wait while a hold file or another window's marker exists"] --> B["Require a wake assertion (caffeinate -i -s)"]
    B --> C["Wait until no CI job runs"]
    C --> D["Stop the CI runner services"]
    D --> E{"Timing-window marker taken atomically?"}
    E -->|no| X["Stop the window: restart the runner services (fail closed)"]
    E -->|yes| F{"After running builds finish: a listener or worker left?"}
    F -->|yes| X
    F -->|no| G["Per item: 90 s idle"]
    G --> H["Display off (pmset displaysleepnow)"]
    H --> I["Run the item under the GPU lock"]
    I --> J["Judge the item from its own output"]
    J --> K{"More items?"}
    K -->|yes| G
    K -->|no| L["Restart the runner services and remove the marker"]
    L --> M["Display check from pmset's log"]
```

Read it from the top: each diamond is a fail-closed check, and a "no" on the marker or a "yes" on a left-over listener or worker stops the window before any timed run.

| Control | What it does | Why |
|---|---|---|
| Hold files | The driver waits while a hold file exists (one per driver kind). | The maintainer uses the Mac. Timing taken while the maintainer works is not valid. |
| STOP files | A driver skips every item that has not started. | A clean early stop. |
| Wake assertion | Each driver executes itself again under `caffeinate -i -s`. A check then requires a `PreventUserIdleSystemSleep` assertion held by `caffeinate`, else the driver stops. | On 2026-12-07 an overnight campaign was invalid: the Mac slept on battery. On 2026-12-12 idle sleep disconnected a CI runner mid-job. An assertion that only prevents display sleep is not sufficient. |
| Runner services | The driver stops the five self-hosted runner services. It verifies that no listener and no worker is left. An exit trap restarts them. | A CI job shares the CPU and the power budget. |
| The marker (`timing-window-active`) | The qualification, state-probe and standalone-window drivers take it atomically (`noclobber`). The qualification driver writes its output path into it. An exit trap removes it. | Every build, test or other GPU job checks it first. |
| Marker scope (2026-12-14 18:15) | The marker covers the whole window, cool-downs included. While it exists, no other GPU work runs, smoke runs included. Smoke and reference runs refuse at once. The GPU-step guard waits until the marker is gone. A smoke or reference run that sees a marker appear stops its process. | Work in a cool-down heats the chip and loads the CPU. |
| Running builds | Maven and Surefire processes that run when the window opens finish first. | The same CPU-load reason. |
| Display off | `pmset displaysleepnow` before each timed process, only inside a window that holds the marker. | The display state moves GPU speed (section 2.5). |
| Display rule (2026-12-14) | Only a timing run inside a declared window may turn the display off. Probes and smoke runs outside a window never touch the display. | On 2026-12-14 standalone probes outside a window turned the display off while the maintainer worked. |
| Mac untouched | Any keyboard or trackpad input wakes the display. The maintainer gets a notice at the start and at the end of each window. | Ladder A's 32K block ran with the display on and had to run again. |
| Power-state logger | Every 20 s: wake assertion held and by whom, power mode, AC, CPU speed and scheduler limits. | A record to join to runs by time. |
| Edit and read only | No builds or tests during the window. | Principle 6. |

The ladder window driver is older than the others, and it differs in three points. It creates the marker without the atomic check. It waits only for its own hold file, not for another window's marker. After the stop, it verifies only that no runner listener is left.

### 2.4 Cool-downs, thermal state and clocks

**Cool-downs.** Every timed process starts after a 90 s idle (since 2026-12-08).
- The M4 Max throttles its GPU by 10–15% within minutes of sustained load (`bench/README.md`). Back-to-back 32K runs drifted by about 18%: the same build gave 26.7 and then 31.4 ms of GPU time per step.
- Example: DynamisGPU 2.0 first looked 2.96% slower at 32K decode in a back-to-back campaign. With a 90 s idle before each run, most of the gap went away. The records disagree on the rest: [runtime.md](runtime.md) gives 0.95% over four ABBA pairs; the research log gives about 0.8% over three clean pairs.
- The `sustained` section of `bench/run.py` runs back to back on purpose and reports the last two runs: the steady thermal state.

**Thermal state.** A small tool reads `NSProcessInfo.thermalState` (0 nominal, 1 fair, 2 serious, 3 critical) and the low-power mode. Each covariate snapshot holds it (section 4.4). The A/B window's clock log reads it at every sample.

**Clock logging.** `macmon` reads Apple's IOReport counters without administrator rights.

| Harness | Interval | Coverage |
|---|---|---|
| A/B window clock log | 2 s | The whole window. GPU frequency, active ratio and power; GPU and CPU temperature; P-cluster frequency; fans; thermal state. The A/B judge gives the medians over each run's interval. |
| State probe and qualification | 100 ms | Per process, on alternate processes of each arm (a seeded phase). The summary compares the slow rate with `macmon` on and off. |

Example (A/B window, 2026-12-15 00:15–01:08): GPU clock median 1394–1448 MHz in every run; GPU 83–91 °C; CPU 59–71 °C; thermal state nominal, with some "fair" samples in two 32K rounds.

A `powermetrics` cross-check of `macmon`'s GPU frequency exists, but it needs a password-free `sudo` entry for one exact command line. That entry was not present, so the check has not run.

### 2.5 The display check

On 2026-12-13 an overnight run found that the display moves GPU speed. At 32K, display-on runs were 2.3% slower (`generate()` 40.66 against 41.61 tok/s). Background load moved runs between GPU states.

The display check reads the "Display is turned on" and "Display is turned off" events from `pmset -g log`:
- Per run, it adds the seconds with the display on between the run's start and its end.
- A run with the display on for more than 2 s is a display-on run. The driver turns the display off at the run's start, and that takes about a second.
- A run that starts before the log's display history, or a measured run with no start time, is "unknown". Unknown counts as display on.
- An unreadable power log, or a log with no display events, stops the check.
- Its exit status is the verdict too (1 if any measured run had the display on).

The standalone-window driver uses a window-level form: any "Display is turned on" event after the window's start marks the whole window as not clean. The power-state logger does not poll the display, because one `pmset -g log` call costs about 4.6 s of CPU.

### 2.6 OS and Metal versions, and the update freeze

Metal compiles MSL at run time with the OS's compiler. DynamisGPU compiles on each pipeline call, with no cache. Thus a macOS update can change the compiled kernels between two builds with the same source.

- Every campaign records `sw_vers` (product version and build) in its environment record.
- The Phase 3 provenance record holds, for one frozen arm:
  - per-kernel shader-source hashes and the specialization constants of each pipeline;
  - compiled-library hashes: each source compiled offline with the runtime's options (safe math, precise FP32 functions, `fp contract(off)`), twice, and the two libraries must be byte-identical;
  - the toolchain: macOS build, Metal framework version, offline compiler version.
- The comparison gates on the compiler inputs (source bytes, entry point, constants, options). The offline library hash is secondary.
- **Freeze:** no macOS update on the benchmark Mac until the release is tagged. Before the release run, compare `sw_vers` with the record. A difference stops the release. Then run the four captures and one short ABBA confirmation window again before the tag.
- Automatic macOS update download and install are off. On 2026-12-15 08:09 the setting that installs security responses was still on. It can change the OS build. Only an administrator can change it.

## 3. GPU measurement

### 3.1 Where each time comes from

| Quantity | Engine source | What it covers |
|---|---|---|
| GPU time per step | `StepTiming.gpuNs()` from `LlamaModel.lastStep()` (each `decode()` step); the per-step GPU times in `lastGeneration()` (each `generate()` step; Phase 3 build) | DynamisGPU's completion data for the step's command buffer: GPUEndTime − GPUStartTime. One command buffer only, not the time between buffers. |
| Wall time per `decode()` step | `System.nanoTime()` around `decode()` in `BenchRun`; `StepTiming.wallNs()` | From building the command to the returned logits. `decode()` reads back the full FP32 logit row. |
| Time to first token | `GenerationTiming.timeToFirstTokenNs()` | From the call to the first selected token: prompt processing plus selection. |
| Inter-token gap (wall per token) | `GenerationTiming.interTokenNs()` | From the host's read of one token to its read of the next. |
| Per-dispatch GPU time | `StepTiming.dispatches()` while `profileDispatches(true)` is on | Each dispatch in its own encoder with its own timestamps (section 3.2). |
| Steps submitted ahead | The session's pipelining counter, read once after a request (Phase 3 build) | Proves that pipelining was on. |

```mermaid
sequenceDiagram
    participant H as Host thread (GPU owner)
    participant Q as Command queue
    participant G as GPU
    H->>Q: Encode and submit step n
    Q->>G: Command buffer n runs (GPUStartTime n)
    H->>Q: Encode and submit step n+1 ahead (pipelining)
    Note over G: Step n+1 gathers token n on the device
    G-->>Q: Command buffer n completes (GPUEndTime n)
    Q-->>H: Completion data with the GPU time of step n
    H->>H: Read token n (4 bytes) and check for a stop
    Q->>G: Command buffer n+1 runs
    Note over G: GPU ms per step = GPUEndTime minus GPUStartTime of one buffer
    Note over H: Wall per token = time from the read of token n-1 to the read of token n
    Note over H,G: Host gap = wall per token minus GPU ms per step
    Note over H,G: Unpipelined steps: the first step and a step that takes a new KV page
```

Read it from the top: the host submits step n+1 before step n completes, so the GPU time covers one buffer, the wall time covers the host's view from token to token, and the host gap is their difference.

**No added waits, readbacks or synchronization.** `generate()` waits for each step anyway, because it needs the drawn token. It then reads the command buffer's GPU time and the host time of the token read. A harness reads `lastGeneration()` once, after the request.
- The recording on/off check (2026-12-15, 3 pairs at 4K) showed no measurable cost. ON/OFF ratio of the medians: 0.9950 (pairs 0.9934, 0.9950, 1.0042: both signs, inside the 0.64% within-mode spread). Pipelining stayed on (125 steps submitted ahead in every run), and the tokens were identical.

**Absolute GPU timestamps are not available.** DynamisGPU 2.1.0 gives only the difference GPUEndTime − GPUStartTime. The engine releases each submission when it completes the step. The maintainer's decision (2026-12-14): "not now". Durations plus the host read times are sufficient.

**Step numbers.** In a request, step 0 is the prompt's last pass, which draws token 0. Decode steps 1–127 draw tokens 1–127. The registered GPU metric is the median over decode steps 1–127. The qualification also reports steps 1–16 against steps 17–127 as supplementary data.

### 3.2 Unprofiled and profiled runs

`profileDispatches(true)` puts each dispatch in its own encoder and records its GPU time with its label. `BenchRun` replaces the digits in each label with `#` and sums the time per label.

The profile changes what it measures:
- Summed dispatch times exceed the unprofiled step by 0.01–0.58 ms, depending on depth.
- It misstates small kernels. The K/V projection profiled at about 1,000 µs per step at 4K and 32K, but at about 680 µs at other depths, while the unprofiled totals did not move.
- An unrelated change moved profiled `attention.decode` by 142 µs (4K) and 233 µs (32K). The unprofiled GPU time did not show it.

Rules:
- A profiled run never gives a headline number.
- `bench/report.py` scales the per-dispatch times so that they sum to the unprofiled GPU time per token of the same run.
- In `BenchRun`, the profiled cycle runs after all timed cycles.
- No timed process of the qualification profiles. The driver refuses a command that would profile in a timed process, and the result parser fails such a run.
- Rank and accept a change by an unprofiled A/B: arms interleaved in one window, display off, wall per token through `generate()` plus unprofiled GPU time per step.

**Transfer to the engine.** A profiled or standalone saving does not transfer one to one:

| Kind of change | Measured transfer | Source |
|---|---|---|
| GEMV-type (bandwidth-bound) | 0.86 at 4K, 0.85 at 32K of the profiled saving | Ladder S1, 2026-12-14 |
| Latency-bound kernel on the critical path (the RMS norm) | 1.27 at 4K, 1.05 at 32K | Ladder N, 2026-12-14 |
| A removed dispatch | About 4 µs at 4K and 1.6 µs at 32K per dispatch | Ladder A, 2026-12-13 |

### 3.3 Shader-timeline traces

Metal System Trace records kernel durations that miss part of each kernel. The recorded durations also come in 1.29 µs steps. Example: MLX's first 32K attention pass had a recorded median of 259.6 µs, but its dependent second pass started 301.5 µs after it.

Rule: compare kernel times between engines from a trace only on the start-to-dependent-start basis, or from standalone unprofiled timings on one basis.

### 3.4 The canary

A canary is a kernel that the experiment does not change. Its time shows the machine state of a run, which the run's own timings cannot show. On 2026-12-09 one 32K run ran every kernel about 50% slow.

| Harness | Canary | Rule |
|---|---|---|
| `bench/run.py` | `norm.rms`, `rope`, `attention.decode.exact#`, `attention.combine` (`inputs.json` `canary_kernels`), from one profiled decode cycle at the end of each timed run | A deviation above 5% (`canary_tolerance`) from the median of the runs at the same depth and tier makes the run invalid. A depth with one run has no canary. With two runs, both fail if they differ by more than 10%. |
| Phase 2a step campaigns | Q4_K `ffn_down` (`qgemm.skinny.q#k.down`) | A per-arm reference. Band 5%; 16% at 32K, because the canary itself has two levels there (about 2,930 and 3,255 µs). |
| Ladder harness | `qgemm.skinny.q#k.down`, from the profiled decode cycle | Recorded and reported, not judged. In the 2026-12-15 A/B it showed that two 32K pairs had their runs in different states (about 2,920 against 3,260 µs). |
| Qualification | None: no timed process profiles | The slow-state rule (section 3.5), the covariates (section 4.4) and `macmon` replace it. |
| State probe (`CAN` arm) | A canary trio of about 2 ms each: an FMA latency chain, FMA throughput over the whole GPU, a 1 GiB read | Measures core clock and memory separately. |

Choose canaries per experiment, from kernels whose inputs and neighbours the change does not touch. A latency-bound kernel next to a changed kernel is not a canary: in Phase 2a W1 the same RMS norm measured 6–7% slower beside the new GEMVs. To compare builds, override `canary_kernels` through `EXPRESSO_BENCH_SUITE`.

### 3.5 The slow state and per-state medians

In some runs the GPU decodes in a slower clock state for the whole request.
- At 4K, 12 of 63 `BenchRun` requests ran ×1.15–1.21 GPU time per step, from the first decode step to the last. Each of those requests followed two profiled cycles in the same process.
- At 32K, generation flipped between about 40 and 42.4 tok/s from run to run. The display and background load moved it (2026-12-13).
- The slow state is attributed to heat history. A Phase 7 sustained-load test (back-to-back requests, no cool-downs, all three engines) will test that.

**The rule (approved 2026-12-14 17:25; one rule for every engine):** a run is slow if its per-step time is more than 1.08 × that engine's fast level at that depth.
- The fast level is the median of the lowest quarter of the engine's valid runs at the depth, with at least 3 runs.
- Per-step time: llama.cpp, eval ms per run; MLX, the median gap between tokens; ExpressoInference, the median GPU ms per decode step.
- 1.08 lies between the known levels: fast ×1.00, slow ×1.15–1.21.
- Do not mix up the fast level and the fast-state median. In the state probe the 4K fast level was 13.130 ms; 13.27 ms was the fast-state median.

ExpressoInference has two more rules beside the main rule. The summary gives their agreement with it:
- the REF rule: the request's GPU ms per step over the same process's REF cycle (a later, unprofiled 128-token `generate()`) is more than 1.05;
- the wall-gap rule: 1.08 × the fast level of the median wall gap.

Report the slow rate with its Wilson 95% interval, and the fast-state and slow-state medians beside the overall median.

| Record | Slow runs |
|---|---|
| State probe, 4K, 2026-12-14 (90 s cool-down per process) | 0 of 50 with a profiled cycle first, 0 of 50 without (Wilson 0–7% each; Fisher p = 1.0) |
| Qualification, 4K, 2026-12-15 | 0 of 15 for every engine (0–20%) |
| Qualification, 32K, 2026-12-15 | llama.cpp 8 of 15 (30–75%); EI default 4 of 15 (11–52%); MLX 0 of 15; EI fast exact 0 of 15 |

**Slow steps inside a run** are a separate measure:
- The Phase 3 `BenchRun` counts steps whose GPU time is more than 105% of the run's median.
- The metrics slice flags a step whose wall time is more than 105% of the rolling median of the previous 64 steps of the same kind, once 16 steps are in.
- Depth-curve gates judge per-step medians and report bursts of slow steps separately.

### 3.6 Route checks

A route check shows which kernel routes the decode steps actually take. It is untimed: one process per case, under the GPU lock. After an unprofiled prefill to the depth, the process runs one profiled `generate()` of 32 tokens. It records two kinds of evidence:
1. **Route state.** After the steps, it reads by reflection the state of every kernel object the engine's graph holds: the fast-norm flag, the one-row and geometry flags, the up+gate variant, the decode-attention kernels, the engine's layer counts. A member that the build does not have reads `absent`.
2. **Dispatch labels per step.** It counts the raw labels of each of the 32 steps. Every step's route labels must equal the most common set. The device-side token gather (`embed/embedding`) is counted but not judged: the first step and a step that takes a new KV page run unpipelined and do not have it.

Two routes have no label of their own: the fast and the generic norm both write `norm.rms`, and g1c writes the same label as the shipped up+gate. For these, the route state and the call counts are the evidence.

**Disclosure.** The first route check (2026-12-14 23:26) compared every step with step 1, the page-taking step, and failed all 6 files. The cause was the check, not the engine. The corrected check (2026-12-15 00:15) and a full rerun gave "ROUTES AS INTENDED".

**In the qualification.**
- An expected-routes file comes from the route check of the build to qualify. It holds, per numeric mode, the expected route state and the labels per step at each depth. Values must be equal and of the same type (`true` is not `1`).
- Every process of ours records its route state after the request, by reflection, with no GPU work. A missing, unparsed or different value fails the run.
- Only the two untimed reference processes profile one 32-step cycle. If their labels differ from the file, the campaign stops before any timed run.
- Result on 2026-12-15: routes as expected in 30 of 30 timed runs of ours at each depth.

## 4. CPU (host) measurement

### 4.1 Wall time against GPU time

The host gap is the wall time per token that the GPU time does not explain:

**host gap (ms) = 1000 / tok/s − GPU ms per step (p50)**

- The A/B judge computes it per run and then takes the median per arm and depth. The ladder summary gives the other form, median wall − median GPU. The A/B judge reports both.
- `bench/report.py` gives "Host ms/token" as ms per token − GPU ms per token, for `decode()`.

| Build and record | 4K | 32K |
|---|---:|---:|
| 0.2.0, no pipelining (2026-12-12) | 1.20 ms | 1.23 ms |
| 0.2.0 in the Phase 2b overnight run, every clock state (2026-12-13) | Not in that run | 1.11–1.18 ms |
| Phase 3, one-row SKINNY arm, pipelined (2026-12-14 morning) | 0.105 ms | 0.155 ms |
| The same arm, evening A/B (2026-12-15 00:15–01:08) | 0.154 ms | 0.225 ms |
| Integrated build, same A/B | 0.167 ms | 0.222 ms |

The rise from morning to evening in the same build is not explained. It is an open item: the next session takes one untimed JFR sample of the final build (section 6.5).

### 4.2 Pipelining hides host work; it does not remove it

Before pipelining, the host submitted each step only after it read the previous token. The GPU was idle while the host encoded about 418 dispatches, submitted, waited and read back.

With pipelining (Phase 3 build):
- The host encodes and submits step n+1 before step n completes. Step n+1's first dispatch gathers the embedding row of the token that step n wrote on the device.
- The 4-byte token read trails one step behind. The host checks for a stop on that token. At a stop, it discards the extra step and truncates its KV position.
- The first step and a step that takes a new KV page run unpipelined. At the session's length limit, the final step also runs unpipelined. Before a KV growth, the engine drains the pipeline.

The host work of about 1.2 ms per token still occurs. It runs while the GPU works on the step before. Phases 4 and 7 add host work (speculation, batching), so they need a per-step host budget.

### 4.3 Warm-up policy

| Harness | Warm-up | Reason |
|---|---|---|
| `bench/BenchRun.java` | An untimed short prompt (up to 512 tokens) and one decode before the timed prompt; then one full untimed decode cycle at the depth; one untimed `generate()` cycle before the timed ones. | Compiles the pipelines and lets the GPU clock ramp up after the cool-down. An 8-token warm-up left the first timed cycle up to 7% slow at shallow depths. `llama-bench` and `mlx_lm.benchmark` also warm up. |
| Ladder harness | `BenchRun`'s warm-up, plus one discarded run of the first arm per depth. | The ladder's metric is `generate()` after a warm-up cycle. |
| Qualification | None in any engine: llama.cpp `--no-warmup`; MLX and ours have none. One request per fresh process. | Like-for-like with an application's request. |
| Phase 2a step campaigns | A stability warm-up: discard rounds until each arm's rate agrees within 1% across two consecutive rounds (at most 8). Record the count per context. | A fixed 32K primer did not absorb the 4K→32K transition (2026-12-10). |
| Any probe | Discard the first timed cell in each process (2026-12-10). | The first timed cell in a process flipped between 251 and 270 ms where later identical cells held 251–254 ms. |

**Pipeline creation.** On the Phase 3 build the engine creates every decode pipeline at load: 39 pipelines instead of 27, for 3–4 ms more load time. `-Dexpresso.eagerPipelines=false` restores lazy creation. Lazy creation in decode step 1 cost 1.4–1.9 ms in the first gap of each process with a warm system shader cache. The cost with a cold shader cache is not recorded.

**JIT.** No harness controls JIT warm-up separately. The load profile (section 6.4) showed that loads 2 and 3 in a warm JVM took as long as load 1. A JIT cost on the decode path is not recorded.

**Other engines.** `llama-bench` saves the KV state to host memory (about 512 MiB at 4K) between its depth prefill and the timed generation, even with `-r 1`. `--no-warmup` removes only its 1-token warm-up decode. Thus `llama-bench` is a secondary reference only. `mlx_lm.benchmark` warms up with a whole request; the qualification's MLX process does not.

### 4.4 Covariates recorded per run

The covariate snapshot tool writes one JSON line before each timed process (in the state probe, at each cell's start, so that `top`'s 1 s sample lands on the untimed prefix). A command that fails, times out or gives nothing parsable leaves its field empty and adds a line to `errors`.

| Covariate | Source | Use |
|---|---|---|
| Thermal state, low-power mode | `NSProcessInfo` (the thermal-state tool) | Thermal flag |
| Thermal and performance warnings; CPU speed limit, scheduler limit, available CPUs | `pmset -g therm` | Thermal flag |
| Power mode, AC | `pmset -g`, `pmset -g batt` | Validity: power mode 2 and AC |
| Load averages | `sysctl vm.loadavg` | Background load |
| Memory status level, VM pressure level, swap used | `sysctl` | Memory pressure |
| Active CI workers | `pgrep -f 'bin/Runner[.]Worker'` | Validity: must be 0; an error counts as not 0 |
| Top 8 processes by CPU | `top -l 2`, the second (instantaneous) sample | Background CPU |

The **thermal flag** is set when the thermal state is above nominal, a thermal or performance warning is present, or a CPU speed or scheduler limit is below 100. The qualification summary gives the slow rate with the flag set and clear.

During each run, the ladder and qualification drivers also take **machine samples every 20 s**: memory status, VM pressure, swap, load and the top 8 processes. The qualification driver checks for a CI job every 5 s during a run; the ladder harness checks at the end of each run. Both read sleep and wake events from `pmset -g log` after the run. `bench/run.py` also reads the runners' `Worker_*-utc.log` files, to find a CI job that overlapped a run or its idle.

### 4.5 Process environment

- Every engine run is a fresh JVM: `java --enable-native-access=ALL-UNNAMED -Xmx10g`.
- The qualification removes the variables that would silently change a run: `JAVA_TOOL_OPTIONS`, `_JAVA_OPTIONS`, `JDK_JAVA_OPTIONS`, `LLAMA_ARG_*`, `GGML_*`.
- Our arms run with exactly the JVM flags of the arm's bits record. Each process reports its `expresso.*` and `qual.*` properties, and they must be equal to the expected set.
- The qualification counts a process's timeout from the moment it gets the GPU lock, not from its start: max(900 s, 12 × the process estimate).

## 5. Memory

### 5.1 The bandwidth floor

Decode reads every weight once per token, so memory bandwidth sets a floor on the time per token.

**bytes per token = every tensor except `token_embd` + 131,072 B of KV per key attended**

- The engine gathers one row of `token_embd` per token, so the floor leaves it out. `bench/report.py` reads the tensor sizes from the GGUF header.
- KV per key: 32 layers × 8 KV heads × 128 dimensions × 2 (K and V) × 2 B (FP16) = 131,072 B.
- The floor uses the mean decode position. For 128 decode tokens after a prompt of D tokens, that is D + 64.
- **floor (tok/s) = 498.7 GB/s ÷ bytes per token.** % of floor = measured tok/s ÷ floor tok/s.
- MLX's affine 4-bit format (groups of 64) reads about 8.6% fewer weight bytes than Q4_K_M (4.222 GB per token, `bench/inputs.json`). MLX gets its own floor.

| Depth | Mean decode position | Q4_K_M bytes per token | Q4_K_M floor | MLX 4-bit bytes per token | MLX floor |
|---|---:|---:|---:|---:|---:|
| 4K | 4,160 | 5.163 GB | 96.6 tok/s | 4.767 GB | 104.6 tok/s |
| 32K | 32,832 | 8.921 GB | 55.9 tok/s | 8.525 GB | 58.5 tok/s |

Example, the qualification on 2026-12-15 (% of own floor): at 4K, llama.cpp 84.1%, MLX 87.6%, EI default 84.4%, EI fast exact 78.0%; at 32K, 76.4%, 87.0%, 82.7% and 83.0%.

Percent-of-floor figures overstate efficiency by about 5% against the measured peak read (section 5.2). The floor and the gate stay at 498.7 GB/s (the maintainer, 2026-12-14).

### 5.2 Reference and peak read bandwidth

**The reference.** `bench/bandwidth.py` runs in the pinned MLX environment. It times a sum over a 4 GiB FP32 array (read) and a scale of it (copy: read plus write). After one untimed call, it gives the median of 12 timed repeats. Phase 1 measured 498.7 GB/s. On 2026-12-14 the same method gave 502–505 GB/s.

**The measured peak.** Hand-written read kernels, timed by command-buffer timestamps, display off, 20 repeats × 3 rounds:
- the best pattern gave 525.7 GB/s (median of three rounds; maximum 526.9): 20,480 threadgroups × 256 threads over 32 cold 128 MiB buffers. That is 96% of the theoretical 546 GB/s.
- Other patterns (wider loads, more loads in flight, two buffers) gave 493–512 GB/s.
- **The records disagree on why the best pattern is fast.** The research log says four 16-byte loads in flight per thread. A later analysis found about 1.6 loads per thread (the 4-deep unrolled loop never runs) and that bytes per thread decide.

### 5.3 Cold and warm kernel timing

Warm-cache kernel timings exceed the DRAM rate, because the weights come from the system cache. Example: MLX's 4096×4096 Q4 GEMV at 1 row measured 1,010–1,013 GB/s warm against 503–512 GB/s cold.

Rules:
- A per-kernel comparison cycles through at least 256 MiB of distinct weight copies, so that no call finds its weights in a cache.
- The per-kernel table of `bench/report.py` gives a floor per kernel: the bytes the kernel reads ÷ the reference bandwidth. Norms, RoPE, KV writes and the attention combine are latency-bound and get no floor.
- A read rate can depend on depth. The decode attention read rate rose from 203 GB/s at 1K to 435 GB/s at 32K (Phase 2b). Thus decode time is not linear in depth, and from Phase 3 on each depth is judged against a fixed non-attention cost plus attention's measured time, within 2%.

### 5.4 KV pages and growth

- `LlamaModel.kvUsage()` gives tokens per page, pages in the pool, pages in use and the high-water mark. `BenchRun` reports the high-water mark in MiB (high-water pages × 64 tokens × 131,072 B).
- A sequence that outgrows its reservation grows the pools geometrically, one layer at a time, by reallocation and copy. The step waits. `LlamaModel.KvGrowth` records pages before and after, and the pause.
- A growth pause probe (a DynamisMLKernels test probe, not in this repository) measured, at the start and the end of the Phase 2b overnight run (3 repeats each):

| Growth | Bytes copied | Median pause | Copy rate at the median |
|---|---:|---:|---:|
| 32,768 → 65,536 tokens | 4.00 GiB | 198.0 ms and 189.9 ms | 22–23 GB/s |
| 131,072 → 262,144 tokens | 16.00 GiB | 743.1 ms and 733.8 ms | 23 GB/s |

The zero-fill of the new pages takes most of the pause. Phase 7 plans to allocate the next pools in the background.

### 5.5 Load time

`LlamaModel.loadTimes()` splits a load into phases (wall-clock nanoseconds; `totalReadyNs` contains the others): `ggufOpenAndValidationNs`, `matrixRepackNs`, `uploadAndWaitNs`, `reconstructionRangeNs`.
- `BenchRun` writes `total_ms`, `repack_ms`, `upload_ms`, `open_validate_ms` and the wall time of `LlamaModel.open`.
- The qualification's process of ours writes `open_ms` (the wall time of `LlamaModel.open`) and `load_total_ms` in every run. Thus the qualification holds 60 fresh-process loads with the GGUF file in the page cache, display off, after a cool-down.

| Record | Load |
|---|---|
| Phase 2b build (the Phase 3 baselines on the 2b head) | 13.4 s: repack 12.1 s, upload 0.79 s |
| Qualification, `open_ms` medians | 15,434 ms (EI default 4K; range 14,237–16,031), 15,356 ms (fast exact 4K), 15,448 ms (default 32K), 15,410 ms (fast exact 32K) |

The Phase 3 exit target, a warm load in 3 s or less from a repack cache, was missed and carried forward. Section 6.4 shows where the time goes.

### 5.6 Java heap and footprint

- Every engine JVM runs with `-Xmx10g`.
- `bench/run.py` runs each command under `/usr/bin/time -l` and records the peak memory footprint.
- MLX reports its own peak memory (`peak_memory_gb`).
- Memory status, VM pressure and swap are in each covariate snapshot and machine sample (section 4.4).

## 6. JFR

### 6.1 Rules

- JFR runs only in untimed processes. A recording changes the timing it observes. The host-gap harness prints its own host gaps "for the report only".
- Each JFR process runs under the GPU-step guard: no CI job, no timing window, the GPU lock held.
- A JFR result attributes time. It never gives a speed figure.

### 6.2 Recordings and settings

| Recording | How it starts | Settings | Periods | Scope |
|---|---|---|---|---|
| Load profile (2026-12-15) | On the command line | The JDK's `profile` configuration | Java execution samples every 10 ms (the configuration's value, as the record states). Native method sample period: the configuration's value, not recorded separately. | Three `LlamaModel.open` calls in one process, as the qualification opens the model. Nothing is generated. |
| Host-gap harness | In the process (`jdk.jfr.Recording`) | The `profile` configuration | `jdk.ExecutionSample` and `jdk.NativeMethodSample` every 1 ms | An unprofiled prefill, one unrecorded `generate()` cycle, then 20 recorded cycles of 128 greedy tokens at 4K (12 at 32K). No dispatch profiling. |
| Metrics overhead test (option) | `-Dexpresso.metricsOverhead.jfr=true` | Not recorded | Not recorded | Adds a recording during the metrics-on arm. |

### 6.3 How recordings are analysed

```mermaid
flowchart LR
    A["Untimed process under the GPU-step guard"] --> B["JFR recording, profile settings (command line or in the process)"]
    B --> C["Recording file (.jfr)"]
    C --> D["jfr print --json"]
    D --> E["By thread"]
    D --> F["By top frame (self)"]
    D --> G["By method, inclusive"]
    D --> H["By caller path (first engine frame)"]
    E --> T["Attribution table"]
    F --> T
    G --> T
    H --> T
```

Read it from left to right: one untimed recording becomes JSON, the samples are counted four ways, and the counts go into one attribution table.

1. Print the samples: `jfr print --json --events jdk.ExecutionSample,jdk.NativeMethodSample --stack-depth 64 FILE.jfr`.
2. Name each frame `Class.method`. Count each sample:
   - **by thread** (`sampledThread`);
   - **by top frame** (self time: the first frame of the stack);
   - **by method, inclusive** (each method once per sample, wherever it is on the stack);
   - **by caller path**: the frames above the method that holds the time. In the load profile, the first engine frame above the kernel library's repack named the caller.
3. Normalize: per 1,000 decode steps (host gap), or as a share of all samples (load). A sample stands for about one sampling period of one thread's time.
4. For a comparison of two builds, list the methods whose inclusive count per 1,000 steps rose most. Count named suspect groups by pattern.
5. Fail closed: a missing recording, a missing step count or unparsed JSON stops the comparison ("JFR COMPARE FAIL").

The JFR comparer (not in this repository) does steps 1–5 for the thread, top-frame and inclusive counts. The script that made the load profile's caller counts is not recorded.

### 6.4 Example: the load profile (2026-12-15)

- Three loads in one process took 16,617, 15,378 and 15,363 ms. Loads 2 and 3 in a warm JVM were as slow as load 1. Thus JIT warm-up and shader compilation are not the cost.
- 3,040 of 3,108 Java execution samples (98%) are in the DynamisMLKernels repack of GGUF blocks into the engine's matrix layout (`GgufBlocks.fromGgml`). All are on the main thread: the repack is single-threaded.
- By caller: `MetalGraph.weight` 2,768, the embedding table 153, the stacked q|k|v 119.
- At the 10 ms period that is about 31 s of the 47 s recording. Native samples account for about 1 s. The rest is not in Java samples. No pipeline or shader frames appear.
- Decision: the lever for the load target is the repack (a parallel repack, or the repacked-weight cache), not precompiled shaders.

### 6.5 Example: the host-gap tooling

The A/B rule of 2026-12-14 (section 8.2) had a registered host-gap trigger: if the integrated build's median host gap exceeded the other arm's by more than 0.030 ms at either depth, no qualification would start. Instead, an untimed JFR sample of the encode path on both arms would run. The suspects were named in advance: the sampler's retirement probe, and the fast routes' precondition checks.

The tooling (the host-gap harness and the JFR comparer) was prepared for that case. The trigger did not fire: the differences were +0.014 ms at 4K and −0.003 ms at 32K. Thus the tooling has no result yet. For the open host-gap rise (section 4.1), the next session takes one untimed JFR sample of the final build.

### 6.6 The metrics slice's JFR events

The observability slice (on a Phase 3 branch, not yet on `main`) adds metrics and five JFR events: `org.dynamisengine.expresso.Prefill`, `DecodeStep`, `Sampler`, `KvGrowth` and `Admission`.
- Off by default. `-Dexpresso.metrics=true` collects from open. `LlamaModel.collectMetrics(boolean)` switches between requests.
- An event is recorded only while a JFR recording enables it. Where the `jdk.jfr` module is missing, the events are off.
- The slice reads only values the host already holds after a step: no timestamps of its own, no dispatch, no buffer access.
- The CPU-measured hook cost is about 20 ns per `generate()` step, with no allocation per step without a recording.
- **Gate 1:** bits unchanged with metrics on (28 of 28 files, both modes).
- **Gate 2:** overhead below 0.5% of a 4K step. The overhead test appends 4,095 tokens once, then runs `generate()` pipelined for 128 greedy tokens, metrics off and on, ABBA over 12 pairs after 2 warm-up runs per arm. Overhead = the median over pairs of (median inter-token time on ÷ off) − 1. It must be below 0.005, and every run must draw the same tokens.
- Status at the time of writing (2026-12-15 morning): gate 1 had started; gate 2 waits for a timing window. Results: not recorded.

## 7. Harnesses and designs

### 7.1 Overview

| Harness | Where | Metric | Used for |
|---|---|---|---|
| Public bench (`run.py`, `BenchRun.java`, `report.py`, `bandwidth.py`, `publish.py`) | `bench/` | Prompt and decode by depth, `generate()`, per-kernel floors, external comparison | The published tables |
| Ladder harness (window driver, campaign, summary) | Local work area | `generate()` tok/s after a warm-up cycle; paired ratios | Ranking and keeping changes |
| Qualification driver (window driver, campaign, summary, our process, route probe) | Local work area | Each engine's own decode rate straight after the prefill | Judging the tiers |
| ABBA harnesses (prompt-rate ABBA, recording on/off) | Local work area | A per-pair ratio | A single question with a registered rule |
| Standalone-window driver | Local work area | Each item's own judge | Kernel probes in a window |
| Standalone and level-2 probes | DynamisMLKernels test classes | Unprofiled GPU time per call, cold | Kernel decisions |
| Bits gate, bits record, route check | Local work area; the logit gate is `scripts/checkpoint.py` | Byte equality; route state | The precondition of timing |
| JFR harnesses (load profile, host-gap harness, JFR comparer) | Local work area | Sample attribution | Untimed attribution |

### 7.2 The public bench harness

`bench/README.md` describes it in full. In short:
- `python3 bench/run.py OUTPUT` verifies every pinned input (`bench/inputs.json`, `oracle/llama-cpp.json`), builds the engine and the llama.cpp oracle from source, and records the machine, the OS build, the power mode and every input hash in `environment.json`.
- It runs the sections `gates`, `bandwidth`, `sweep`, `repeats`, `profile`, `llama.cpp`, `mlx` and `sustained`. Each run is a fresh process with a 90 s idle first, logged in `runs.jsonl`.
- `bench/report.py` writes `report.md` and `results.json`. It excludes invalid runs and canary failures and lists them.
- The depth sweep runs twice, ascending then descending, and the report takes the median per depth. Repeat spread gate: 1% or less. Smooth-fit gate: each depth within 2% of the straight-line fit.
- `bench/publish.py` copies a record into the repository without logit dumps or compiled classes. It writes the home directory as `~`.

The public `BenchRun` on `main` records the wall and GPU time of each `decode()` step and the wall time of `generate()`. The Phase 3 `BenchRun` (on the Phase 3 branch) adds `generate()`'s per-step GPU time, a slow-step count, one profiled `generate()` cycle, and a final long-prompt request: `generate()` over the whole prompt from an empty session, as an application makes it.

### 7.3 The ladder

```mermaid
flowchart LR
    W["Discarded run of arm A"] --> R0["Round 0: A, B, C"]
    R0 --> R1["Round 1: B, C, A"]
    R1 --> R2["Round 2: C, A, B"]
    R2 --> P["Paired ratio per round: each arm against the arm before it"]
```

Read it from left to right: after one discarded run, each round runs every arm once in a rotated order, so each arm takes every slot, and each round gives one paired ratio per step.

- **Arms** are JVM flag sets on frozen arm builds, in ladder order (for example: base, +pipelining, +fused q|k|v). In a same-binary ladder all arms share one build and differ only in flags. A ladder can also compare two frozen builds, as the 2026-12-15 A/B did.
- **Per depth:** one discarded run of the first arm, then R rounds (5 by default; 3 in the A/B). Round r runs the arms rotated by r.
- **Every run:** `BenchRun` with 4 decode cycles and 4 `generate()` cycles of 128 tokens, then the profiled cycles and the long-prompt request; CI wait, 90 s cool-down, display off, the GPU lock, machine samples every 20 s.
- **Summary per depth and arm (medians over rounds):** `generate()` tok/s, wall ms per token (1000 ÷ tok/s), `generate()` GPU ms, host gap, `decode()` tok/s, the canary.
- **Each step against its predecessor, paired within a round:** the tok/s ratio (median and range), the wall ms saved, the GPU and host-gap changes.
- **Apart from the medians:** slow steps per run, and the long-prompt request (first token, mean of the first 16 gaps against the last 64).
- **Not the qualification metric.** The ladder measures `generate()` after a warm-up cycle.

### 7.4 The matched three-engine qualification

```mermaid
flowchart TD
    A["Preflight: bits record, prompt record, expected routes, llama.cpp linkage, MLX pins, model hash"] -->|refused| X["Stop before any GPU work"]
    A -->|pass| B["Two untimed reference processes: EI default and EI fast exact"]
    B -->|fail| Y["Abort before any timed run: a failed or short reference"]
    B -->|pass| C["Round r of N = 15"]
    C --> D["Four engines in a seeded shuffled order"]
    D --> E["Each run: CI wait, 90 s idle, display off, covariates, GPU lock, fresh process"]
    E --> F{"Run valid?"}
    F -->|no| G["Excluded, with its reasons"]
    F -->|yes| H["Kept"]
    G --> I{"More rounds?"}
    H --> I
    I -->|yes| C
    I -->|no| J["Display check, then the summary"]
    J --> K["Per-engine medians, slow rule, parity, D8, tier"]
```

Read it from the top: the preflight and the references can stop the campaign before any timed run, and after that each run is kept or excluded on its own.

| Parameter | Value |
|---|---|
| Engines (arms) | llama.cpp b12977, MLX 0.32.5, EI default, EI fast exact |
| Runs | N = 15 per engine per depth; one depth per window (on 2026-12-15: 4K 01:36–03:35, then 32K 03:35–07:32) |
| Process | A fresh process per run, one request, no warm-up, no profiled cycle |
| Order | Two untimed references first, then N rounds; each round the four engines in an order drawn from a recorded seed |
| Prompt | The first D ids of the Phase 1 token inventory, BOS first, raw (no chat template); verified to tokenize the same with llama.cpp's tokenizer |
| Prompt counts | Each run records its engine's own prompt token count. It must equal D in every engine. |
| Generation | Exactly 128 tokens, greedy, end-of-generation ignored |
| llama.cpp | `llama-completion` built from the oracle source and linked only to the oracle's own libraries (hashes checked). `--no-warmup --ignore-eos --temp 0 -fa on -ngl 99`; context D + 128. Its verbose prompt ids must hash to the prompt's. Figures from its own timings: prompt eval, eval (127 runs), sampling. |
| MLX | One `stream_generate` in the pinned environment (no torch), the prompt as token ids, greedy, end-of-sequence ids emptied. Figures: `mlx_lm`'s own prompt and generation rates. |
| Ours | One `generate()` over the raw prompt from an empty session, greedy. Then the REF cycles, then the route state. |
| References | Our two untimed reference processes give the tokens that every timed run of ours must equal. |
| Tiers | 4K: 82 / 78 / 75 tok/s; 32K: 47.5 / 45.3 / 43.4 tok/s (registered 2026-12-14 08:20). The tier is judged on EI default's median decode rate only. |

**Figures per engine (each engine's own figure, median over valid runs):**
- Decode rate: llama.cpp, 127 eval runs ÷ eval time; MLX, its generation rate; ours, 127 ÷ the sum of the 127 gaps after the first token.
- Per-step time: llama.cpp, eval ms per run; MLX, the median gap between tokens; ours, the median GPU ms per decode step, with the median wall gap beside it.
- Prompt rate: ours, D ÷ time to first token; llama.cpp, its prompt eval rate; MLX, its own prompt rate.
- Complete-request latency, and the p95 decode ms per token.
- Sampling: llama.cpp reports it separately. MLX does not expose it. Ours draws on the device inside each step. Our sampler costs about 19–24 µs per token.

**The summary also gives:** per-state medians and the slow rate (section 3.5); the three parity claims (llama.cpp parity, MLX normalized, MLX absolute); the tier reached and the distance to the next tier in µs per token; D8 (fast exact within 15% of default on decode); steps 1–16 against 17–127; the slow rate by `macmon` and thermal flag; every excluded run with its reasons.

**Result (2026-12-15):** 4K 01:36–03:35 and 32K 03:35–07:32; 120 of 120 timed runs valid.

### 7.5 ABBA windows

```mermaid
flowchart LR
    A1["A"] --> B1["B"]
    B1 --> B2["B"]
    B2 --> A2["A"]
    A2 --> B3["B"]
    B3 --> A3["A"]
    A3 --> A4["A"]
    A4 --> B4["B"]
    B4 --> J["Ratios from the adjacent pairs"]
```

Read it from left to right: an A B B A block followed by a B A A B block gives each arm every position, and each adjacent A–B pair gives one ratio.

An ABBA window answers one question with a rule registered before the data. Examples:

| Window | Design | Rule |
|---|---|---|
| DynamisGPU 1.17.1 qualification (2026-12-08) | Eight fresh JVMs per workload, ABBAABBA | Paired changes per pair |
| DynamisGPU 2.0, campaign 7 (2026-12-08) | Four ABBA pairs, 90 s idle before each run | Paired changes |
| Phase 2a step campaigns | ABBA rounds after a stability warm-up | Per-pair ratios |
| Recording on/off (2026-12-15) | 3 ON and 3 OFF processes in seeded pairs at 4K | ON/OFF ratio of the medians; steps ahead equal; tokens identical |
| Prompt-rate ABBA (registered 2026-12-15 08:08) | Per depth, 16 fresh processes: bench A B B A, ttft B A A B, bench B A A B, ttft A B B A (A = the Phase 2b build, B = the qualified build) | Section 8.3. Not yet run at the time of writing. |
| Metrics overhead (gate 2) | 12 pairs in one process after 2 warm-ups per arm | Overhead below 0.5% |

In the prompt-rate ABBA, "bench" is `BenchRun`'s prompt method (an untimed warm-up, then one timed `prefill()`). "ttft" is the qualification's method (`generate()` from an empty session, no warm-up, time to first token).

### 7.6 Standalone kernel probes and level-2 transfer

- **Anchor first.** Before you design a performance-critical kernel, time llama.cpp's Metal kernel (and MLX's, where it can run alone) at our shapes. Derive our kernel from the fastest reference. To price one of our constraints, fork the reference and change only that one thing. Build each fork with DynamisGPU's compile settings: safe math, precise math functions, `fp contract(off)`, the software exp.
- **One harness.** The harness method alone moved one kernel's ratio to llama.cpp between 0.92× and 1.49× (2026-12-10). Bursty or synchronous submissions let the clocks drop; long runs throttle. Thus judge an adaptation's cost by a same-harness A/B against the stripped reference structure, each cell after a 90 s cool-down, interleaved. Give cross-harness ratios only with a method caveat.
- **Standalone probes** (DynamisMLKernels test classes) time one kernel unprofiled, by command-buffer timestamps, on cold weights. They run under the GPU lock and inside a window.
- **Level 2** times a producer → GEMV → consumer sequence in one command buffer, unprofiled and cold (for example: norm → q|k|v → RoPE). Transfer = the level-2 delta ÷ the standalone delta, per kernel family.
- **The 1% rule.** For an access-pattern change, build once and run one A/B. Stop if the gain is under 1%.
- **Bits.** A variant that is to ship must be bit-identical to the shipped kernel. A probe that only prices a bound (for example the hardware exp2 in decode attention) is never shipped.

### 7.7 The bits gate

The bits gate driver (not in this repository) runs `scripts/checkpoint.py` four times, each under the GPU lock:

| Capture | Mode | Prefill precision | Logit files |
|---|---|---|---|
| 4K, default | Default | FP16 reconstruction (`direct`) | 9 |
| 32K, default | Default | `direct` | 5 |
| 4K, fast exact | `-Dexpresso.numeric=fast-exact` | `packed` | 9 |
| 32K, fast exact | Fast exact | `packed` | 5 |

- Before the runs, it checks the pinned kernel jar's shader manifest (the SHA-256 over every `.metal`, `.spv` and `.properties` entry, as `.github/scripts/install-pinned-kernels.sh` computes it). It builds the engine against the pinned repository only.
- It compares each logit file with the capture byte for byte. A missing file stops the gate. The last line is `bits gate: PASS` or `bits gate: FAIL`.
- `checkpoint.py` also applies the llama.cpp gates against the reference logits: KL ≤ 0.01, max abs ≤ 1, RMS ≤ 0.15, top-1 within the top 5.
- **The bits record** ties a gate run to one frozen arm. It accepts only a clean worktree at the arm's commits, manifest equal to the arm's, the arm's engine jar and runtime jars (by SHA-256), and 28 of 28 comparisons, which it computes again. The qualification preflight checks the record again and computes the 28 comparisons again.
- CI's Apple job checks the 4K default and 4K fast exact captures byte for byte on each change (`.github/workflows/ci.yml`).

## 8. Statistics and decisions

### 8.1 Statistics in use

| Statistic | Definition | Where |
|---|---|---|
| Median over runs | The headline figure per arm, engine and depth | Every harness |
| Nearest-rank percentile (p95) | The value at rank ⌈0.95·n⌉ | `BenchRun`, the qualification, the metrics slice |
| Paired ratio | Arm ÷ arm within one round or one ABBA pair; median and range | Ladders, A/B, ABBA windows |
| Spread | (max − min) ÷ median | Repeat spread gate (≤ 1%), recording check |
| Fit residual | Distance of a depth's median from the straight-line fit, or (from Phase 3 on) from the per-depth model | `bench/report.py`; depth-curve gates |
| Wilson 95% interval | Score interval with z = 1.96, for a rate k of n | Slow rates |
| Fisher's exact test | Two-sided p for a 2 × 2 table of slow and fast runs | State probe (profiled cycle against none: p = 1.0); 32K qualification (EI default 4 of 15 against llama.cpp 8 of 15: p = 0.26; MLX 0 of 15 against the pooled 12 of 30: p = 0.0038) |
| Exact rank-sum test | One-sided exact p from the ranks | 32K time to first token against the slow state: the 4 slow runs held ranks 11, 12, 14 and 15 of 15 (p = 4/1365 = 0.0029) |
| Spearman's rho | Rank correlation | The same data: rho = 0.55 |
| Interquartile range | The middle half of per-process values | Shared-KV speed windows |

The qualification summary computes the Wilson intervals. The Fisher and rank-sum values for the 32K qualification were computed for the gate report, not by the summary.

### 8.2 Rules registered before the data

| Rule | Registered | Key thresholds |
|---|---|---|
| Phase 3 closing rule and tiers | 2026-12-14 08:20 | Tiers 82 / 78 / 75 tok/s at 4K, 47.5 / 45.3 / 43.4 at 32K; close at the highest tier reached |
| Qualification metric | 2026-12-14 09:55 | Each engine's median, decode straight after the prefill |
| Qualification method | 2026-12-14 13:50 | Same shape for all three engines, fresh process, own timings |
| Approved protocol | 2026-12-14 17:25 | N = 15, exactly 128 tokens, raw prompt, greedy, the 1.08 slow rule, D8 in the same session |
| Fold keep rule | Written 21:22 on 2026-12-14 (the record corrects an earlier "21:35"); the first fold run started 21:26:38 | Section 8.3 |
| Integrated A/B rule | 2026-12-14 23:28; host-gap addition 23:35 (its measure written 23:31) | Section 8.3 |
| Prompt-rate ABBA | 2026-12-15 08:08 | Section 8.3 |

### 8.3 Verdict words

| Judge | Verdicts | Rule |
|---|---|---|
| Fold keep rule (ladder) | KEEP, EXCLUDE, BORDERLINE | KEEP: at 4K the median paired gain is ≥ 1% and every round is faster, and at 32K the median ratio is ≥ 1.000. EXCLUDE: the 4K median ratio is ≤ 1.000, or at 32K the median is below 1.000 with every round below 1.000. BORDERLINE: anything else; the maintainer decides, and with no answer in about 10 minutes the change is excluded. |
| Integrated A/B judge | QUALIFY, NO QUALIFICATION, A/B FAIL | SLOWER BEYOND NOISE at a depth: (median ratio < 0.990 and every ratio < 1.000) or median ratio < 0.970. A host-gap rise above 0.030 ms at either depth also gives NO QUALIFICATION. Fewer than 2 valid pairs at a depth: A/B FAIL. |
| Prompt-rate ABBA judge | BUILD REGRESSION, NO BUILD DIFFERENCE, BUILD MIXED; METHOD DIFFERENCE, NO METHOD DIFFERENCE, METHOD MIXED; PROMPT ABBA FAIL | BUILD REGRESSION: for both methods, median pair ratio > 1.010 and every pair > 1.000. NO BUILD DIFFERENCE: within 1.000 ± 0.010, or pairs on both sides of 1.000. METHOD DIFFERENCE: for both builds, median(ttft) ÷ median(bench) > 1.010. |
| Route check | ROUTES AS INTENDED, ROUTE CHECK FAIL | Section 3.6 |
| Bits gate | PASS, FAIL | 28 of 28 byte-identical |
| D8 | PASS, FAIL | Fast exact ÷ default per-token decode time ≤ 1.15 |
| Tier | Tier 1, 2, 3 or none | The default arm's median against the registered tiers |
| Kernel access-pattern change | Keep or stop | Stop if the gain is under 1% |
| A criterion changed after the data | "not met as specified; explained by …" | Never a retroactive pass |

## 9. Validity and exclusions

### 9.1 What makes a run invalid

| Condition | How it is found | Effect |
|---|---|---|
| Non-zero exit, no completion marker, a missing or unparsed result, a timeout | The run's own output | Failed |
| Display on for more than 2 s, or unknown | The display check (section 2.5) | Excluded |
| A CI job during the run or its idle, a CI worker in the snapshot, or a failed CI check | Runner logs, the CI watch, the covariate snapshot | Excluded |
| A sleep or wake event, or an unreadable power log | `pmset -g log` after the run | Excluded |
| Not on AC, or not in High Power mode | Before the run (refused) and after it | Refused or excluded |
| Engine-reported prompt count not equal to the depth | Each engine's own count | Excluded |
| Generated tokens not exactly 128 | Each engine's own count | Excluded |
| Our tokens not equal to the reference process's tokens | Token hash | Excluded |
| Routes not as expected | Route state against the expected-routes file | Failed; a reference with different labels stops the campaign |
| A profiled cycle in a timed process | Command guard and result parser | Failed |
| JVM properties not exactly the expected set | The process's own record | Failed |
| Covariate snapshot missing or with an error | The snapshot file | Excluded; a run that claims success without its snapshot stops the summary |
| `macmon` planned but no output | The run directory | Excluded |
| Per-step series short (fewer than 128 GPU steps or 127 gaps) or unparsed | The run's record | Excluded |
| Canary deviation above 5% | `bench/report.py` | Invalid |
| A STOP file present | The driver | Skipped |

A smoke or reference-only campaign is never summarized as results. Every excluded run is listed with its reasons.

### 9.2 What a reported result states

- **Builds:** the engine commit and the DynamisMLKernels commit; the engine jar and runtime jar SHA-256 values; the shader manifest digest; the JVM flags of the bits record.
- **Inputs:** the model SHA-256; the prompt or token inventory hash; the llama.cpp commit and build manifest; the MLX package pins and model revision.
- **Machine:** the macOS version and build; the Metal versions where a provenance record exists; the power mode.
- **Method:** the harness and its metric; the depth; N per arm; the seed of the order; the window's start and end time; cool-down and display handling.
- **Rule:** the registered rule and its registration time.
- **Validity:** the bits record, the route result, the display check, and every exclusion with its reason.
- **Results:** medians with their ranges, the paired ratios, per-state medians and slow rates with intervals. Keep measured figures and projections in separate tables.
