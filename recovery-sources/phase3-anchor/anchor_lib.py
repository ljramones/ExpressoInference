#!/usr/bin/env python3
"""Helpers for run-anchor.sh (stdlib only; run with `python3 -I`).

  anchor_lib.py floors FLOOR_INPUTS DEPTH [DEPTH ...]         per-model, per-engine bandwidth floors
  anchor_lib.py depth RENDERED_JSONL                           tokens of lane 0's rendered prompt
  anchor_lib.py tuning RESULT_JSON                             loads, searched, refused, unprepared, pinned
  anchor_lib.py record OUT RUN_DIR MODEL ENGINE DEPTH_LABEL ROLE ROUND WINDOW_START START END EXIT POWER_BEFORE
                                                               append one run to OUT/runs.jsonl (exit 3 if invalid)
  anchor_lib.py refused OUT ROLE                               tuning offers refused for want of budget in ROLE runs
  anchor_lib.py stable OUT MODEL DEPTH_LABEL ROUND             exit 0 when warm-up ROUND and ROUND-1 agree within 1%
  anchor_lib.py power | power-ok                               AC/power-mode state (power-ok exits 1 if not ready)
  anchor_lib.py dispatches LOG TOKENS                          llama.cpp encodes/barriers/encoders per token
  anchor_lib.py attribution RESULT_JSON                        Magnitude per-entry attribution
  anchor_lib.py survey DIR                                     Magnitude survey decode rows
  anchor_lib.py tbo FILE                                       test-backend-ops perf lines
  anchor_lib.py summarize OUT FLOOR_INPUTS                     OUT/results.json and OUT/results.md
  anchor_lib.py kernels-summary OUT                            OUT/kernels.md

A run's record carries its parsed decode figures and its validity: exit 0, no sleep/wake in the
run, no GitHub Actions job overlapping its cool-down or run, AC power and the required power mode
before and after, and for Magnitude a plain decode (one token per step, mode plain) that searched
no tuning. Headline decode tok/s is the mean over the measured tokens for both engines
(llama-bench: n_gen / time with -r 1; Magnitude: 1000 / window.wall_ms_per_step); Magnitude's own
median-step figure is reported beside it. Cells report the median over valid runs.
"""
import calendar
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

RUNNER_DIAG = os.environ.get("ANCHOR_RUNNER_DIAG") or str(Path.home() / "actions-runner/*/_diag")
REQUIRE_POWERMODE = os.environ.get("REQUIRE_POWERMODE", "2")
OUTLIER = 0.05
STABLE = 0.01
HERE = Path(__file__).resolve().parent
MODEL_ORDER = {"llama3-8b": 0, "qwen35-9b": 1}  # primary first
MODEL_TITLE = {"llama3-8b": "PRIMARY: Llama 3.0 8B Q4_K_M", "qwen35-9b": "SECONDARY: Qwen3.5-9B Q4_K_M"}


def cmd(*c):
    return subprocess.run(c, capture_output=True, text=True).stdout.strip()


def power_state():
    batt = cmd("/usr/bin/pmset", "-g", "batt").splitlines()
    mode = re.search(r"^\s*powermode\s+(\d+)", cmd("/usr/bin/pmset", "-g"), re.M)
    source = batt[0] if batt else ""
    return dict(source=source, on_ac="'AC Power'" in source, powermode=mode.group(1) if mode else None)


def power_ok(p):
    return bool(p.get("on_ac")) and (REQUIRE_POWERMODE in ("", "any") or p.get("powermode") == REQUIRE_POWERMODE)


def sleep_events(start, end):
    events = []
    for line in cmd("/usr/bin/pmset", "-g", "log").splitlines():
        if " Sleep  " not in line and "Wake  " not in line:
            continue
        try:
            stamp = time.mktime(time.strptime(line[:25], "%Y-%m-%d %H:%M:%S %z"))
        except ValueError:
            continue
        if start - 1 <= stamp <= end + 1:
            events.append(line.strip()[:120])
    return events


def ci_jobs(start, end):
    jobs = []
    for log_file in glob.glob(os.path.join(RUNNER_DIAG, "Worker_*-utc.log")):
        stamp = re.search(r"Worker_(\d{8}-\d{6})-utc\.log$", log_file)
        if not stamp:
            continue
        began = calendar.timegm(time.strptime(stamp.group(1), "%Y%m%d-%H%M%S"))
        if began <= end and os.path.getmtime(log_file) >= start:
            jobs.append(os.path.relpath(log_file, Path.home()))
    return sorted(jobs)


# ------------------------------------------------------------------ floors

def floor(inputs, model, engine, position):
    m = inputs["models"][model]
    e = m["engines"][engine]
    w = e.get("weights_read_per_token", m["weights"]["read_per_token"])
    total = w + e["kv_bytes_per_token"] * position + e.get("recurrent_bytes_per_token", 0)
    bw = inputs["bandwidth_bytes_per_second"]
    return dict(bytes=total, ms=total / bw * 1e3, tok_s=bw / total)


def cmd_floors(path, *depths):
    inputs = json.loads(Path(path).read_text())
    print(f"bandwidth {inputs['bandwidth_bytes_per_second'] / 1e9:.1f} GB/s; {inputs['formula']}")
    print(f"{'model':10s} {'engine':10s} {'P':>7s} {'W B':>14s} {'KV B':>14s} {'state r+w B':>12s} {'total B':>14s} {'ms/tok':>8s} {'tok/s':>7s}")
    for model in sorted(inputs["models"], key=lambda m: MODEL_ORDER.get(m, 9)):
        m = inputs["models"][model]
        for depth in map(int, depths):
            for engine, e in m["engines"].items():
                f = floor(inputs, model, engine, depth)
                print(f"{model:10s} {engine:10s} {depth:7d} {e.get('weights_read_per_token', m['weights']['read_per_token']):14,d} {e['kv_bytes_per_token'] * depth:14,d} "
                      f"{e.get('recurrent_bytes_per_token', 0):12,d} {f['bytes']:14,d} {f['ms']:8.3f} {f['tok_s']:7.2f}")


# ------------------------------------------------------------------ parsing

def cmd_depth(path):
    for line in open(path):
        print(len(json.loads(line)["tokens"]))
        return


def tuning_summary(result):
    loads = result["measurements"]["tuning"]["outcome"]["loads"]
    def total(key):
        return sum(int(load.get(key) or 0) for load in loads)
    return dict(loads=len(loads), works=[load.get("work") for load in loads], searched=total("searched"),
                stored=total("stored"), refused=total("refused"), unprepared=total("unprepared"),
                pinned=sum(int(load["pinned"].get("replayed", 0)) + int(load["pinned"].get("defaults", 0)) for load in loads),
                budget_seconds=result["measurements"]["tuning"]["budget_seconds"],
                tuning_seconds=[load.get("tuning_seconds") for load in loads])


def cmd_tuning(path):
    t = tuning_summary(json.loads(Path(path).read_text()))
    print(" ".join(f"{k}={v}" for k, v in t.items()))


def parse_llama(run_dir):
    tests = json.loads((run_dir / "stdout.log").read_text())
    gen = [t for t in tests if t.get("n_gen", 0) > 0 and t.get("n_prompt", 0) == 0]
    if len(gen) != 1:
        raise ValueError(f"expected one generation test, found {len(gen)}")
    t = gen[0]
    return dict(tok_s=t["avg_ts"], samples_ts=t["samples_ts"], depth=t["n_depth"], n_gen=t["n_gen"],
                mean_position=t["n_depth"] + t["n_gen"] / 2, flash_attn=t["flash_attn"], type_k=t["type_k"],
                type_v=t["type_v"], n_ubatch=t["n_ubatch"], n_batch=t["n_batch"], n_gpu_layers=t["n_gpu_layers"],
                build_commit=t["build_commit"], test_time=t["test_time"])


def parse_mlx(run_dir):
    """mlx_lm.benchmark output: `Timing with prompt_tokens=P, generation_tokens=G, batch_size=1.` and
    `Trial 1:  prompt_tps=..., generation_tps=..., peak_memory=..., total_time=...`."""
    text = (run_dir / "stdout.log").read_text()
    timing = re.search(r"prompt_tokens=(\d+), generation_tokens=(\d+)", text)
    trial = re.findall(r"Trial \d+:\s+prompt_tps=([\d.]+), generation_tps=([\d.]+), peak_memory=([\d.]+)", text)
    if not timing or not trial:
        raise ValueError("no mlx_lm.benchmark trial")
    p, g = int(timing.group(1)), int(timing.group(2))
    prompt_tps, gen_tps, peak = map(float, trial[-1])
    return dict(tok_s=gen_tps, prompt_tps=prompt_tps, peak_memory_gb=peak, depth=p, n_gen=g, mean_position=p + g / 2)


def magnitude_submissions_per_step(window):
    """Command buffers committed per decode step in the timed window (`idle.between_runs.by_submission`)."""
    rows = ((window.get("idle") or {}).get("between_runs") or {}).get("by_submission") or []
    return sum(r.get("submissions_per_step", 0) for r in rows) or None


def parse_magnitude(run_dir):
    result = json.loads((run_dir / "harness" / "result.json").read_text())
    speed = result["measurements"]["speed"]
    decode = [c for c in speed if c["phase"] == "decode"]
    prefill = [c for c in speed if c["phase"] == "prefill"]
    if len(decode) != 1:
        raise ValueError(f"expected one decode cell, found {len(decode)}")
    c = decode[0]
    d = c["detail"]
    w = d["window"]
    warm, steps = d["warm_steps"], len(d["steps"])
    history = c["history_tokens"][0]
    return dict(tok_s=1e3 / w["wall_ms_per_step"], tok_s_median_step=c["tokens_per_second"],
                median_ms=d["median_ms"], wall_ms_per_step=w["wall_ms_per_step"],
                device_busy_ms_per_step=w["device_busy_ms_per_step"], tokens_per_step=d["tokens_per_step"],
                submissions_per_step=magnitude_submissions_per_step(w),
                mode=c.get("mode"), lookahead=d.get("lookahead"), depth=history, warm=warm, steps=steps,
                mean_position=history + warm + steps / 2, two_row_passes=(d.get("two_row") or {}).get("passes"),
                prefill_tok_s=prefill[0]["tokens_per_second"] if prefill else None,
                tuning=tuning_summary(result), build=result.get("build"))


def cmd_record(out, run_dir, model, engine, depth_label, role, rnd, window_start, start, end, code, power_before):
    out, run_dir = Path(out), Path(run_dir)
    window_start, start, end, code = float(window_start), float(start), float(end), int(code)
    before = json.loads(power_before)
    after = power_state()
    rec = dict(model=model, engine=engine, depth_label=depth_label, role=role, round=int(rnd), dir=str(run_dir.relative_to(out)),
               exit=code, started=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(start)),
               seconds=round(end - start, 1), cooldown_seconds=round(start - window_start, 1),
               power_before=before, power_after=after, therm_after=cmd("/usr/bin/pmset", "-g", "therm"),
               sleep_events=sleep_events(start, end), ci_jobs=ci_jobs(window_start, end))
    footprint = None
    stderr = run_dir / "stderr.log"
    if stderr.exists():
        m = re.search(r"(\d+)\s+peak memory footprint", stderr.read_text(errors="replace"))
        footprint = int(m.group(1)) if m else None
    rec["peak_footprint_bytes"] = footprint
    problems = []
    if code != 0:
        problems.append(f"exit {code}")
    if rec["sleep_events"]:
        problems.append("sleep/wake during run")
    if rec["ci_jobs"]:
        problems.append("CI job overlapped")
    if not power_ok(before) or not power_ok(after):
        problems.append("not on AC / wrong power mode")
    if code == 0:
        try:
            rec["result"] = {"llama.cpp": parse_llama, "mlx": parse_mlx}.get(engine, parse_magnitude)(run_dir)
        except Exception as error:  # noqa: BLE001 - recorded, run marked invalid
            problems.append(f"unparsable result: {error}")
    r = rec.get("result")
    if r and engine == "magnitude":
        if r["tokens_per_step"] != 1.0 or r["mode"] != "plain" or (r["two_row_passes"] or 0) != 0:
            problems.append("not a plain one-token-per-step decode")
        if role in ("timed", "warmup") and (r["tuning"]["searched"] or r["tuning"]["unprepared"] or "prepare" in r["tuning"]["works"]):
            problems.append("tuning searched during a timed run")
        if r["tuning"]["pinned"]:
            problems.append("tuning pinned")
        if r["tuning"]["refused"]:
            rec["note"] = "tuning refused work for want of budget (Magnitude's mrig would void this cell)"
    rec["problems"] = problems
    rec["valid"] = not problems
    rec["loadavg_after"] = os.getloadavg()
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    shown = f"{r['tok_s']:.2f} tok/s at depth {r['depth']}" if r else "no result"
    print(f"{time.strftime('%H:%M:%S')} {model} {engine} {depth_label} {role} r{rnd}: {shown} in {rec['seconds']} s, "
          f"valid={rec['valid']}{' (' + '; '.join(problems) + ')' if problems else ''}"
          f"{' NOTE: ' + rec['note'] if rec.get('note') else ''}", flush=True)
    sys.exit(0 if rec["valid"] else 3)


def cmd_refused(out, role):
    """Total tuning offers refused for want of budget over the Magnitude runs of `role`."""
    total = 0
    for line in (Path(out) / "runs.jsonl").open():
        r = json.loads(line)
        if r["engine"] == "magnitude" and r["role"] == role and r.get("result"):
            total += r["result"]["tuning"]["refused"]
    print(total)


# ------------------------------------------------------------------ stability rule

def cmd_stable(out, model, depth_label, rnd):
    """Exit 0 when warm-up round `rnd` and round `rnd`-1 of (model, depth_label) agree within 1% for
    EACH engine (both runs valid), else 1. Prints the comparison."""
    rnd = int(rnd)
    by = {}
    for line in (Path(out) / "runs.jsonl").open():
        r = json.loads(line)
        if r["role"] == "warmup" and r.get("model") == model and r["depth_label"] == depth_label and r["round"] in (rnd - 1, rnd):
            by[(r["engine"], r["round"])] = r
    ok, parts = rnd >= 2, []
    for engine in sorted({e for e, _ in by}):
        a, b = by.get((engine, rnd - 1)), by.get((engine, rnd))
        if not (a and b and a["valid"] and b["valid"]):
            ok = False
            parts.append(f"{engine}: missing or invalid run")
            continue
        x, y = a["result"]["tok_s"], b["result"]["tok_s"]
        diff = abs(y - x) / ((x + y) / 2)
        ok = ok and diff <= STABLE
        parts.append(f"{engine} {x:.2f} -> {y:.2f} ({diff * 100:.2f}%)")
    print(f"{model} {depth_label} warm-up round {rnd}: {'; '.join(parts)}: {'stable' if ok else 'not yet stable'}")
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------ summary

def cmd_summarize(out, floor_inputs):
    out = Path(out)
    inputs = json.loads(Path(floor_inputs).read_text())
    runs = [json.loads(line) for line in (out / "runs.jsonl").open()] if (out / "runs.jsonl").exists() else []
    meta = json.loads((out / "metadata.json").read_text()) if (out / "metadata.json").exists() else {}
    sp = out / "stability.jsonl"
    stability = [json.loads(line) for line in sp.open()] if sp.exists() else []
    cells = {}
    for r in runs:
        if r["role"] == "timed":
            cells.setdefault((r.get("model"), r["depth_label"], r["engine"]), []).append(r)
    order = lambda key: (MODEL_ORDER.get(key[0], 9), int(key[1].rstrip("k")), key[2])
    table = []
    for (model, label, engine), rs in sorted(cells.items(), key=lambda kv: order(kv[0])):
        valid = [r for r in rs if r["valid"]]
        vals = [r["result"]["tok_s"] for r in valid]
        row = dict(model=model, depth_label=label, engine=engine, runs=len(rs), valid=len(valid), tok_s=vals)
        if vals:
            med = statistics.median(vals)
            pos = statistics.median(r["result"]["mean_position"] for r in valid)
            f = floor(inputs, model, engine, pos)
            row.update(median_tok_s=med, min_tok_s=min(vals), max_tok_s=max(vals),
                       spread_pct=(max(vals) - min(vals)) / med * 100,
                       depth=sorted({r["result"]["depth"] for r in valid}), mean_position=pos,
                       floor_ms=f["ms"], floor_tok_s=f["tok_s"], floor_bytes=f["bytes"], pct_of_floor=med / f["tok_s"] * 100,
                       ms_per_token=1e3 / med, outliers=[round(v, 2) for v in vals if abs(v - med) / med > OUTLIER])
            if engine == "magnitude":
                row["median_step_tok_s"] = statistics.median(r["result"]["tok_s_median_step"] for r in valid)
                row["device_busy_ms_per_step"] = statistics.median(r["result"]["device_busy_ms_per_step"] for r in valid)
                subs = [r["result"].get("submissions_per_step") for r in valid if r["result"].get("submissions_per_step")]
                row["command_buffers_per_step"] = statistics.median(subs) if subs else None
                row["tuning_refused"] = any(r["result"]["tuning"]["refused"] for r in valid)
        table.append(row)
    ratios = {}
    for key in sorted({(row["model"], row["depth_label"]) for row in table}, key=lambda k: (MODEL_ORDER.get(k[0], 9), int(k[1].rstrip("k")))):
        by = {row["engine"]: row for row in table if (row["model"], row["depth_label"]) == key and "median_tok_s" in row}
        if "magnitude" in by and "llama.cpp" in by:
            ratios[f"{key[0]} {key[1]}"] = by["magnitude"]["median_tok_s"] / by["llama.cpp"]["median_tok_s"]
        if "mlx" in by and "llama.cpp" in by:
            ratios[f"{key[0]} {key[1]} (MLX / llama.cpp)"] = by["mlx"]["median_tok_s"] / by["llama.cpp"]["median_tok_s"]
    (out / "results.json").write_text(json.dumps(dict(metadata=meta, warmup_stability=stability, cells=table,
                                                      magnitude_over_llama=ratios, floor_inputs=inputs), indent=1) + "\n")
    lines = ["# Phase 3 anchor: Magnitude vs llama.cpp b12977, single-stream decode", ""]
    if meta:
        lines += [f"- Date: {meta.get('date_local')} ({meta.get('date_utc')})",
                  f"- Machine: {meta.get('chip')} {meta.get('gpu_cores')}-core GPU, {meta.get('memory_bytes', 0) / 2**30:.0f} GiB, "
                  f"macOS {meta.get('macos')} ({meta.get('macos_build')})",
                  f"- Power: `{meta.get('pmset_powermode_line')}`, {meta.get('pmset_batt_line')}",
                  f"- Models: " + "; ".join(f"{k} `{v.get('sha256')}`" for k, v in (meta.get('models') or {}).items()),
                  f"- llama.cpp: {meta.get('llama_tag')} `{meta.get('llama_commit')}`; Magnitude: `{meta.get('magnitude_commit')}` "
                  f"(tree {meta.get('magnitude_tree')})",
                  f"- Settings: {meta.get('settings')}", ""]
    lines += [f"Floor = {inputs['formula']} at {inputs['bandwidth_bytes_per_second'] / 1e9:.1f} GB/s (measured stream read; inputs/floor-inputs.json, prep.md).", ""]
    for model in sorted({s["model"] for s in stability} | {row["model"] for row in table}, key=lambda m: MODEL_ORDER.get(m, 9)):
        lines += [f"## {MODEL_TITLE.get(model, model)}", "",
                  "| Depth | Engine | Valid/runs | Decode tok/s (median) | min–max | ms/token | Floor ms | Floor tok/s | % of floor | Depth (tokens) |",
                  "|---|---|---:|---:|---|---:|---:|---:|---:|---|"]
        for row in [r for r in table if r["model"] == model]:
            if "median_tok_s" not in row:
                lines.append(f"| {row['depth_label']} | {row['engine']} | {row['valid']}/{row['runs']} | — | — | — | — | — | — | — |")
                continue
            lines.append(f"| {row['depth_label']} | {row['engine']} | {row['valid']}/{row['runs']} | {row['median_tok_s']:.2f} | "
                         f"{row['min_tok_s']:.2f}–{row['max_tok_s']:.2f} | {row['ms_per_token']:.3f} | {row['floor_ms']:.3f} | "
                         f"{row['floor_tok_s']:.2f} | {row['pct_of_floor']:.1f} | {', '.join(map(str, row['depth']))} |")
        lines.append("")
        for s in [s for s in stability if s["model"] == model]:
            if s["stable"]:
                lines.append(f"- {s['depth_label']}: {s['warmup_rounds']} warm-up round(s) discarded; stable (two consecutive rounds within 1% for each engine)")
            else:
                lines.append(f"- {s['depth_label']}: **UNSTABLE, SKIPPED**: {s.get('reason')}")
        for key, ratio in ratios.items():
            if key.startswith(model + " "):
                lines.append(f"- {key.split(' ', 1)[1]}: Magnitude / llama.cpp = {ratio:.3f}")
        for row in [r for r in table if r["model"] == model and r["engine"] == "magnitude" and "median_tok_s" in r]:
            lines.append(f"- Magnitude {row['depth_label']}: median-step figure (its own headline) {row['median_step_tok_s']:.2f} tok/s; "
                         f"device busy {row['device_busy_ms_per_step']:.3f} ms/step; command buffers/step {row['command_buffers_per_step']}; "
                         f"tuning refused work: {row['tuning_refused']}")
        for row in [r for r in table if r["model"] == model and r.get("outliers")]:
            lines.append(f"- {row['engine']} {row['depth_label']}: runs more than 5% from the cell median: {row['outliers']}")
        lines.append("")
    bad = [r for r in runs if not r["valid"]]
    if bad:
        lines += ["Invalid runs:"] + [f"- {r['dir']}: {'; '.join(r['problems'])}" for r in bad]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ dispatches, barriers, encoders

def dispatch_counts(log_path, tokens):
    """Per decode token from a GGML_METAL_GRAPH_DEBUG=1 llama.cpp log (b12977, n_cb = 1):
    - encodes: `node[...]` lines (views are filtered before encoding; a fused group encodes once);
    - node barriers: encodes NOT marked `(concurrent)`: ggml_metal_op_concurrency_reset issued a
      memoryBarrierWithScope:Buffers before them (ggml-metal-ops.cpp);
    - encoders: `node[    0]` lines: each 256-node chunk is its own command buffer and compute encoder
      (MTLDispatchTypeConcurrent), encoded serially on the calling thread and committed as it fills.
    Op-internal dispatches and barriers (FLASH_ATTN_EXT pad/main/reduce, some fused NORM/BIN) are not
    logged; with the counter build (kernels/make_llama_metal_counters.py), `ggml-metal-count:` lines
    give exact dispatches, barriers and encoders per graph."""
    encoded, concurrent, chunks, fused, by_op, exact = 0, 0, 0, 0, {}, []
    for line in open(log_path, errors="replace"):
        m = re.search(r"node\[\s*(\d+)\] - (\S+)", line)
        if m:
            if "(noop)" in line:
                continue
            encoded += 1
            concurrent += "(concurrent)" in line
            chunks += m.group(1) == "0"
            by_op[m.group(2)] = by_op.get(m.group(2), 0) + 1
        elif re.search(r"fuse \d+ ops", line):
            fused += 1
        c = re.search(r"ggml-metal-count: nodes=(\d+) dispatches=(\d+) barriers=(\d+) encoders=(\d+)", line)
        if c:
            exact.append(tuple(map(int, c.groups())))
    tokens = int(tokens)
    res = dict(tokens=tokens, encodes_per_token=encoded / tokens, node_barriers_per_token=(encoded - concurrent) / tokens,
               concurrent_encodes_per_token=concurrent / tokens, encoders_per_token=chunks / tokens,
               fused_groups_per_token=fused / tokens,
               by_op_per_token={k: v / tokens for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])})
    if exact:
        decode = exact[-tokens:]
        res["exact"] = dict(dispatches=statistics.median(e[1] for e in decode), barriers=statistics.median(e[2] for e in decode),
                            encoders=statistics.median(e[3] for e in decode), graphs=len(exact))
    return res


def cmd_dispatches(log_path, tokens):
    d = dispatch_counts(log_path, tokens)
    print(f"encodes/token {d['encodes_per_token']:.1f}, node barriers {d['node_barriers_per_token']:.1f}, "
          f"concurrent {d['concurrent_encodes_per_token']:.1f}, encoders (command buffers) {d['encoders_per_token']:.1f}, "
          f"fused groups {d['fused_groups_per_token']:.1f}" + (f"; exact {d['exact']}" if "exact" in d else "")
          + "; by op: " + ", ".join(f"{k} {v:g}" for k, v in d["by_op_per_token"].items()))


def schedule_counts(log_path):
    """`seismic-schedule: levels=L launches=N timelines=T` lines (patched Magnitude harness, one per
    Metal submission) after the harness's `decode context=` line, i.e. the decode cell's submissions
    (warm-up and measured steps; the prefill cell's are dropped)."""
    rows, decoding = [], False
    for line in open(log_path, errors="replace"):
        if "magnitude-harness: decode context=" in line:
            decoding = True
        m = re.search(r"seismic-schedule: levels=(\d+) launches=(\d+) timelines=(\d+)", line)
        if m and decoding:
            rows.append(tuple(map(int, m.groups())))
    return rows


def schedule_per_step(rows):
    """Barriers per decode step from the decode cell's schedule lines. The decode cell first prefills its
    history (submissions that occur once or a few times), then repeats the same submissions every step:
    the (levels, launches) patterns seen most often are the step's command buffers. Barriers per command
    buffer = levels - 1 (one concurrent encoder, a buffer barrier between consecutive levels)."""
    from collections import Counter
    patterns = Counter((l, n) for l, n, t in rows if l > 0)
    if not patterns:
        return "not reported (needs patched build)"
    steps = max(patterns.values())
    step = [p for p, c in patterns.items() if c == steps]
    levels = sum(l for l, n in step)
    launches = sum(n for l, n in step)
    return (f"≤ {levels - len(step)} (scheduler: {levels} levels in {len(step)} command buffers, {launches} launches; the interposer counts what reaches Metal; "
            f"{steps} steps; patched build)")


def attribution(result_path):
    result = json.loads(Path(result_path).read_text())
    cell = [c for c in result["measurements"]["speed"] if c["phase"] == "decode"][0]
    return cell["detail"]["attribution"], cell["history_tokens"][0], magnitude_submissions_per_step(cell["detail"]["window"])


def entry_weights():
    p = HERE / "inputs" / "entry-weights.json"
    return json.loads(p.read_text()) if p.exists() else {}


def cmd_attribution(result_path):
    a, depth, subs = attribution(result_path)
    if not a:
        print("no attribution (run with --attribution-steps N)")
        return
    active = sum(e["active_per_step"] for e in a["entries"])
    print(f"history {depth}: {a['steps']} attributed steps, launches timed alone: {a['timed_device_ms_per_step']:.3f} device ms/step, "
          f"{active:g} dispatches/step, {subs} command buffers/step")
    for e in [e for e in a["entries"] if e["active_per_step"]]:
        mean = f"{e['mean_launch_us']:.1f}" if e.get("mean_launch_us") is not None else "-"
        print(f"  {e['entry']:40s} active/step {e['active_per_step']:6g}  {e['device_ms_per_step']:7.3f} ms  mean {mean:>7s} us  {e['share'] * 100:5.1f}%")


# ------------------------------------------------------------------ surveys and test-backend-ops

WEIGHT_PORT = re.compile(r"\b([A-Z]*W)=(\w+?)(?:@|,|$)")


def survey_rows(directory):
    """Per surveyed unit (entry + bindings) and point: default, tuner's choice and fastest median
    microseconds, as mrig's `kernel` instrument reads them. `weight_types`: the unit's weight ports'
    quant types (bindings `OW=q4k@rows32,...`)."""
    def params(c):
        values = {**c.get("statics", {}), **c.get("params", {})}
        for i, launch in enumerate(c.get("launches", [])):
            values.update({f"L{i}.{k}": v for k, v in launch.items()})
        return ",".join(f"{k}={v}" for k, v in sorted(values.items())) or "(none)"
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        survey = json.loads(path.read_text())
        record = survey["result"]
        surveyed = record["method"]["Survey"]["record"]
        times = {}
        for c in record["configurations"]:
            if "Measured" in c["outcome"]:
                times[params(c["configuration"])] = {p["point"]: p["median_seconds"] for p in c["outcome"]["Measured"]["points"]}
        default, chosen = params(record["served"][0]), params(record["overall"])
        statics = survey.get("statics", {})
        weight_types = sorted({t for port, t in WEIGHT_PORT.findall(survey["bindings"]) if port not in ("A",) and t not in ("bf16", "f16", "f32")})
        for point, at in zip(record["points"], surveyed["points"]):
            measured = [w["outcome"]["Measured"]["median_seconds"] for w in at["work"] if "Measured" in w["outcome"]]
            label = point["label"]
            rows.append(dict(entry=survey["entry"], bindings=survey["bindings"], weight_types=weight_types,
                             statics=",".join(f"{k}={v}" for k, v in statics.items() if k in ("D", "Q", "W", "F", "H", "K", "N")),
                             shape=unit_shape(survey["entry"], statics), point=label,
                             default_us=times.get(default, {}).get(label, float("nan")) * 1e6,
                             chosen_us=times.get(chosen, {}).get(label, float("nan")) * 1e6,
                             best_us=min(measured) * 1e6 if measured else float("nan")))
    return rows


def unit_shape(entry, s):
    """(m, k) of a unit's GEMV(s) from its statics: attention_output m=D, k=Q*W; dense_output m=H, k=F;
    dense_expand two GEMVs of m=F, k=H (reported as m=2F)."""
    if entry == "attention_output" and {"D", "Q", "W"} <= s.keys():
        return (s["D"], s["Q"] * s["W"])
    if entry == "dense_output" and {"H", "F"} <= s.keys():
        return (s["H"], s["F"])
    if entry == "dense_expand" and {"H", "F"} <= s.keys():
        return (2 * s["F"], s["H"])
    return None


def cmd_survey(directory):
    for r in survey_rows(directory):
        print(f"{r['entry']} [{r['bindings'][:60]}] types {r['weight_types']} {{{r['statics']}}} {r['point'][:20]:20s} "
              f"default {r['default_us']:8.1f} us  choice {r['chosen_us']:8.1f} us  best {r['best_us']:8.1f} us")


BYTES_PER_VALUE = {"q4_K": 144 / 256, "q5_K": 176 / 256, "q6_K": 210 / 256, "q8_0": 34 / 32, "f16": 2, "bf16": 2, "f32": 4}
Q4K_BYTES = {"q4k": 144 / 256}


def tbo_rows(path):
    """Perf lines of test-backend-ops' console output: `  OP(params):   N runs -   T us/run - ...`,
    with the weight quant type, m, k and GB/s for MUL_MAT (stock cases' type_a/m/k, or a graph-op
    file's first source `type[k,m,..]`)."""
    rows = []
    for line in open(path, errors="replace"):
        m = re.match(r"^\s+(\w+)\((.*)\):\s+(\d+) runs -\s+([\d.]+) us/run", line)
        if not m:
            continue
        op, params, runs, us = m.group(1), m.group(2), int(m.group(3)), float(m.group(4))
        row = dict(op=op, params=params, time_us=us, n_runs=runs)
        shape = re.search(r"type_a=(\w+),type_b=\w+,m=(\d+),n=(\d+),k=(\d+)", params)
        source = re.search(r"sources=(\w+)\[(\d+),(\d+),1,1\]", params)
        if shape:
            wtype, mm, n, k = shape.group(1), int(shape.group(2)), int(shape.group(3)), int(shape.group(4))
        elif source:
            wtype, k, mm, n = source.group(1), int(source.group(2)), int(source.group(3)), 1
        else:
            wtype = None
        if wtype in BYTES_PER_VALUE:
            wb = mm * k * BYTES_PER_VALUE[wtype]
            row.update(type=wtype, m=mm, n=n, k=k, weight_bytes=wb, gb_s=wb / us / 1e3)
        rows.append(row)
    return rows


def cmd_tbo(path):
    for r in tbo_rows(path):
        extra = f" {r['type']} m={r['m']} k={r['k']} {r['weight_bytes'] / 1e6:.1f} MB {r['gb_s']:.1f} GB/s" if "gb_s" in r else ""
        print(f"{r['op']} {r['time_us']:.2f} us/run ({r['n_runs']} runs){extra}  [{r['params'][:90]}]")


def _median(values):
    values = [v for v in values if v == v]
    return statistics.median(values) if values else float("nan")


def metal_count_rows(k):
    """Per-token Metal call counts from `metal-count-<engine>-<model>-t<tokens>.jsonl` pairs (one JSON line
    per process, written by metal_count.dylib at exit): (long - short) / (tokens_long - tokens_short)."""
    found = {}
    for f in k.glob("metal-count-*-t*.jsonl"):
        m = re.match(r"metal-count-(.+?)-(llama3-8b|qwen35-9b)-t(\d+)\.jsonl$", f.name)
        if not m:
            continue
        lines = [json.loads(line) for line in f.open() if line.strip()]
        if not lines:
            continue
        total = {key: sum(x[key] for x in lines) for key in ("dispatches", "barriers", "encoders", "commits")}
        found.setdefault((m.group(1), m.group(2)), {})[int(m.group(3))] = total
    rows = []
    for (engine, model), by in sorted(found.items()):
        if len(by) < 2:
            continue
        short, long = min(by), max(by)
        rows.append(dict(engine=engine, model=model, tokens=(short, long),
                         **{key: (by[long][key] - by[short][key]) / (long - short) for key in by[long]}))
    return rows


def cmd_kernels_summary(out):
    """Write OUT/kernels.md from the per-kernel phase's outputs (OUT/kernels/...)."""
    k = Path(out) / "kernels"
    weights = entry_weights()
    lines = ["# Per-kernel phase", "",
             "Only tensors whose quant type is the same in every file compared enter the GEMV comparison; every "
             "timing carries its quant type. Warm = the same weights every call; r4 = 4 distinct copies (Magnitude's "
             "default 4-layer rotation); cold = >= 256 MiB of distinct copies cycled (no call finds its weights cached).", ""]
    # Q4_K GEMV, n = 1: llama.cpp synthetic (warm / r4 / cold) and Magnitude survey (default r4 / cold / warm).
    gemv = {}
    for kind in ("warm", "r4", "cold"):
        for f in sorted(k.glob(f"tbo-gemv-{kind}-*.txt")):
            for r in tbo_rows(f):
                if r.get("type") == "q4_K":
                    gemv.setdefault((r["m"], r["k"]), {}).setdefault(f"llama.cpp {kind}", []).append(r["time_us"])
    for variant in ("", "-cold", "-warm"):
        for d in sorted(k.glob(f"mag-survey-*{variant}")):
            if variant == "" and (d.name.endswith("-cold") or d.name.endswith("-warm")):
                continue
            label = {"": "Magnitude r4 (default)", "-cold": "Magnitude cold", "-warm": "Magnitude warm"}[variant]
            sdir = d / "survey"
            if not sdir.is_dir():
                continue
            for r in survey_rows(sdir):
                if r["point"] == "m1" and r["weight_types"] == ["q4k"] and r["shape"]:
                    gemv.setdefault(tuple(r["shape"]), {}).setdefault(f"{label} [{r['entry']}]", []).append(r["chosen_us"])
    for f in sorted(k.glob("mlx-gemv-*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            gemv.setdefault((r["m"], r["k"]), {}).setdefault(f"MLX {r['mode']} (4-bit g64, {r['measurements']} meas., spread {r['spread_pct']}%)", []).append(r["us"])
    if gemv:
        lines += ["## 4-bit GEMV, n = 1 (median us per call). llama.cpp and Magnitude: Q4_K; MLX: affine 4-bit group 64 "
                  "(packed + fp16 scales + fp16 biases = 0.5625 * m * k bytes, the same bytes as Q4_K); compare on GB/s", "",
                  "| m | k | Q4_K MB | source | us | GB/s |", "|---:|---:|---:|---|---:|---:|"]
        for (mm, kk), by in sorted(gemv.items()):
            mb = mm * kk * BYTES_PER_VALUE["q4_K"] / 1e6
            for src, vals in sorted(by.items()):
                us = _median(vals)
                lines.append(f"| {mm} | {kk} | {mb:.1f} | {src} | {us:.2f} | {mb * 1e6 / us / 1e3:.1f} |")
        lines += ["", "Magnitude units include fused work: attention_output adds the residual (+16 KB); dense_expand is gate+up "
                  "(m = 2F) with the norm and SiLU*mul.", ""]
    # Q4_K GEMV at 4 and 8 rows (Larry's cliff-check review, 2026-12-10): weights read once per call ideally, so
    # GB/s counts the weight bytes once; "x n=1" is the call time over the same source's 1-row time.
    rowsg = {}
    for kind in ("warm", "cold"):
        for f in sorted(k.glob(f"tbo-gemvrows-{kind}-*.txt")):
            for r in tbo_rows(f):
                if r.get("type") == "q4_K" and r.get("n") in (4, 8):
                    rowsg.setdefault((r["m"], r["k"], r["n"]), {}).setdefault(f"llama.cpp {kind}", []).append(r["time_us"])
    for variant in ("", "-cold", "-warm"):
        for d in sorted(k.glob(f"mag-survey-*{variant}")):
            if variant == "" and (d.name.endswith("-cold") or d.name.endswith("-warm")):
                continue
            label = {"": "Magnitude r4 (default)", "-cold": "Magnitude cold", "-warm": "Magnitude warm"}[variant]
            sdir = d / "survey"
            if not sdir.is_dir():
                continue
            for r in survey_rows(sdir):
                if r["point"] in ("m4", "m8") and r["weight_types"] == ["q4k"] and r["shape"]:
                    rowsg.setdefault(tuple(r["shape"]) + (int(r["point"][1:]),), {}).setdefault(f"{label} [{r['entry']}]", []).append(r["chosen_us"])
    for f in sorted(k.glob("mlx-gemvrows-*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            rowsg.setdefault((r["m"], r["k"], r["rows"]), {}).setdefault(f"MLX {r['mode']}", []).append(r["us"])
    if rowsg:
        lines += ["## 4-bit GEMV at 4 and 8 rows (median us per call; GB/s counts the weight bytes once)", "",
                  "| m | k | rows | source | us | us/row | GB/s | x n=1 |", "|---:|---:|---:|---|---:|---:|---:|---:|"]
        for (mm, kk, n), by in sorted(rowsg.items()):
            mb = mm * kk * BYTES_PER_VALUE["q4_K"] / 1e6
            for src, vals in sorted(by.items()):
                us = _median(vals)
                one = gemv.get((mm, kk), {})
                base = one.get(src) or next((v for key, v in one.items() if key.startswith(src + " ")), None)
                factor = f"{us / _median(base):.2f}" if base else ""
                lines.append(f"| {mm} | {kk} | {n} | {src} | {us:.2f} | {us / n:.2f} | {mb * 1e6 / us / 1e3:.1f} | {factor} |")
        lines += [""]
    for f in sorted(k.glob("tbo-model-*.txt")):
        lines += [f"## llama.cpp decode MUL_MAT ops at the model's shapes ({f.stem})", "",
                  "| type | m | k | us/run | GB/s | compared (uniform type)? |", "|---|---:|---:|---:|---:|---|"]
        for r in tbo_rows(f):
            lines.append(f"| {r.get('type', '')} | {r.get('m', '')} | {r.get('k', '')} | {r['time_us']:.2f} | "
                         f"{r.get('gb_s', float('nan')):.1f} | {'yes' if r.get('type') == 'q4_K' else 'no (' + str(r.get('type')) + ')'} |")
        lines.append("")
    # the uniform instrument: Metal calls counted by the interposer, two decode lengths per engine
    rows = metal_count_rows(k)
    if rows:
        lines += ["## Metal calls per decode token, one instrument for all engines (kernels/metal_count, DYLD_INSERT_LIBRARIES)", "",
                  "Difference between two processes that decode different token counts, divided by the token difference "
                  "(load, prefill and warm-up cancel).", "",
                  "| engine | model | tokens (short, long) | dispatches | barriers | compute encoders | command buffers |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['engine']} | {r['model']} | {r['tokens']} | {r['dispatches']:.1f} | {r['barriers']:.1f} | {r['encoders']:.1f} | {r['commits']:.1f} |")
        lines.append("")
    # dispatches, barriers, encoders
    lines += ["## Dispatches, barriers and encoding per decode token", "",
              "| engine | model | dispatches | barriers | encoders / command buffers | encoding | source |", "|---|---|---:|---:|---:|---|---|"]
    for f in sorted(k.glob("dispatch-*.log")):
        d = dispatch_counts(f, 4)
        exact = d.get("exact")
        lines.append(f"| llama.cpp | {f.stem.removeprefix('dispatch-')} | {exact['dispatches'] if exact else '≥ %.0f (encodes)' % d['encodes_per_token']} | "
                     f"{exact['barriers'] if exact else '≥ %.0f (node barriers)' % d['node_barriers_per_token']} | "
                     f"{exact['encoders'] if exact else '%.0f' % d['encoders_per_token']} | serial (one thread, 256-node chunks committed as encoded); "
                     f"GPU: concurrent encoder, {d['concurrent_encodes_per_token']:.0f} encodes without a barrier | "
                     f"{'counter build' if exact else 'GGML_METAL_GRAPH_DEBUG'} |")
    for d in sorted(k.glob("mag-attr-*")):
        result = d / "harness" / "result.json"
        if not result.exists():
            continue
        a, depth, subs = attribution(result)
        if not a:
            continue
        active = sum(e["active_per_step"] for e in a["entries"])
        sched = schedule_counts(d / "schedule.log") if (d / "schedule.log").exists() else []
        levels = schedule_per_step(sched)
        lines.append(f"| Magnitude | {d.name.removeprefix('mag-attr-')} (history {depth}) | {active:g} | {levels} | {subs} | "
                     "serial (one thread; next step queued before the current completes, lookahead); GPU: one concurrent "
                     "encoder per command buffer, launches grouped by dependency level | attribution + window |")
    lines.append("")
    for d in sorted(k.glob("mag-attr-*")):
        result = d / "harness" / "result.json"
        if not result.exists():
            continue
        a, depth, subs = attribution(result)
        if not a:
            continue
        model = "llama3-8b" if "llama3" in d.name else "qwen35-9b"
        lines += [f"## Magnitude attribution {d.name} (history {depth}; each launch timed alone)", "",
                  "| entry | weights (quant types) | in GEMV comparison | dispatches/step | ms/step | mean us/launch | share |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for e in [e for e in a["entries"] if e["active_per_step"]]:
            base = e["entry"].split("#")[0]
            w = weights.get(model, {}).get(base, {})
            mean = f"{e['mean_launch_us']:.1f}" if e.get("mean_launch_us") is not None else "-"
            lines.append(f"| {e['entry']} | {w.get('tensors', '?')} | {'yes' if w.get('uniform_q4k') else 'no'} | {e['active_per_step']:g} | "
                         f"{e['device_ms_per_step']:.3f} | {mean} | {e['share'] * 100:.1f}% |")
        lines.append("")
    for d in sorted(k.glob("mag-survey-*")):
        sdir = d / "survey"
        if not sdir.is_dir():
            continue
        lines += [f"## Magnitude kernel survey {d.name}, decode point m1", "",
                  "| entry | weight types | statics | default us | choice us | best us |", "|---|---|---|---:|---:|---:|"]
        lines += [f"| {r['entry']} | {','.join(r['weight_types'])} | {r['statics']} | {r['default_us']:.1f} | {r['chosen_us']:.1f} | {r['best_us']:.1f} |"
                  for r in survey_rows(sdir) if r["point"] == "m1"]
        lines.append("")
    (Path(out) / "kernels.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    command, *args = sys.argv[1:]
    {"floors": cmd_floors, "depth": cmd_depth, "tuning": cmd_tuning, "record": cmd_record, "refused": cmd_refused,
     "stable": cmd_stable, "dispatches": cmd_dispatches, "attribution": cmd_attribution, "survey": cmd_survey,
     "tbo": cmd_tbo, "kernels-summary": cmd_kernels_summary,
     "summarize": cmd_summarize, "power": lambda: print(json.dumps(power_state())),
     "power-ok": lambda: sys.exit(0 if power_ok(power_state()) else 1)}[command](*args)


if __name__ == "__main__":
    main()
