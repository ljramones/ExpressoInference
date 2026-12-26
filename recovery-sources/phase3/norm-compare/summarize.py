#!/usr/bin/env python3
"""The NORM block from a run.sh output directory: ours (two runs) and llama.cpp (fork, stock; fusion on and off).

usage: python3 -I summarize.py OUT_DIR
Reads norm-dmk-ours-1.jsonl, norm-dmk-ours-2.jsonl and llama-{fork,stock}-{fused,unfused}.jsonl; missing files show as '-'.
"""
import json
import os
import sys


def load(path):
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        return []
    return rows


def f(v, w=7, p=2):
    return f"{v:{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"


def mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def main(out):
    runs = ["ours-1", "ours-2"]
    ours = {t: load(os.path.join(out, f"norm-dmk-{t}.jsonl")) for t in runs}
    llama = {(b, m): load(os.path.join(out, f"llama-{b}-{m}.jsonl")) for b in ("fork", "stock") for m in ("fused", "unfused")}
    L = []
    P = L.append
    P(f"NORM report: RMS norm at decode, m = 1, D = 4096, eps 1e-5, M4 Max ({out})")

    # ---- ours
    arms, modes = [], []
    for t in runs:
        for r in ours[t]:
            if r.get("header"):
                for a in r["arms"]:
                    if a not in arms:
                        arms.append(a)
            elif r.get("mode") and not r.get("discarded"):
                m = r["mode"] + (f'{r["from"]}->{r["to"]}' if r["mode"] == "marginal" else "")
                if m not in modes:
                    modes.append(m)
    cell = {}
    for t in runs:
        for r in ours[t]:
            if r.get("header") or r.get("discarded"):
                continue
            m = r["mode"] + (f'{r["from"]}->{r["to"]}' if r["mode"] == "marginal" else "")
            cell[(t, r["arm"], m)] = r
    P("NORM ours: us per call, run 1 / run 2. wall = encoders submitted back to back; gpu = command-buffer GPU time;")
    P("NORM ours: marginal = per-call cost from the shorter to the longer chain; profiled = median per dispatch, each in its own encoder")
    for a in arms:
        for m in modes:
            r1, r2 = cell.get(("ours-1", a, m)), cell.get(("ours-2", a, m))
            if r1 is None and r2 is None:
                continue
            if m == "profiled":
                P(f"NORM ours  {a:15} {m:16} median {f(r1 and r1['median_us'])} / {f(r2 and r2['median_us'])}"
                  f"   min {f(r1 and r1['min_us'])} / {f(r2 and r2['min_us'])}")
            else:
                uns = [r for r in (r1, r2) if r is not None and r.get("settled") is False]
                P(f"NORM ours  {a:15} {m:16} wall {f(r1 and r1['wall_us'])} / {f(r2 and r2['wall_us'])}"
                  f"   gpu {f(r1 and r1['gpu_us'])} / {f(r2 and r2['gpu_us'])}{'   (unstable)' if uns else ''}")

    # ---- llama
    P("NORM llama: us per norm step (rms_norm + mul), wall over whole graphs; chain N = one graph of N dependent steps")
    lm = {}
    for (b, m), rows in llama.items():
        for r in rows:
            if r.get("subject") and not r.get("marginal"):
                lm[(b, m, r["chain"])] = r
            elif r.get("marginal"):
                lm[(b, m, "marginal")] = r
            elif "fusion_stats" in r:
                lm[(b, m, "stats")] = r
    chains = sorted({k[2] for k in lm if isinstance(k[2], int)})
    for m in ("fused", "unfused"):
        for n in chains + ["marginal"]:
            vals = []
            for b in ("fork", "stock"):
                r = lm.get((b, m, n))
                flag = " (encode-bound)" if r and r.get("encode_bound") else ""
                flag += " (unsettled)" if r and r.get("settled") is False else ""
                vals.append(f"{b} {f(r and r['us_per_norm'])}{flag}")
            label = f"chain {n}" if n != "marginal" else "marginal"
            if n == "marginal":
                r = lm.get(("fork", m, n)) or lm.get(("stock", m, n))
                if r:
                    label = f"marginal {r['from']}->{r['to']}"
            P(f"NORM llama {m:8} {label:18} " + "   ".join(vals))
    for b in ("fork", "stock"):
        for m in ("fused", "unfused"):
            s = lm.get((b, m, "stats"))
            if s:
                P(f"NORM llama {b} {m}: RMS_NORM+MUL fused {s['rms_norm_mul_fused']} of {s['metal_norm_steps']} steps "
                  f"({'as expected' if s['all_fused'] else 'NOT as expected'})")
            k = lm.get((b, m, chains[-1])) if chains else None
            if k and k.get("launch"):
                la = k["launch"]
                P(f"NORM llama {b} {m}: {la['kernel']}, {la['threads_per_threadgroup']} threads x 1 threadgroup (th_max {la['th_max']})")

    # ---- headline
    def ours_val(arm, mode, key):
        return mean([cell.get((t, arm, mode), {}).get(key) for t in runs])

    marg = next((m for m in modes if m.startswith("marginal")), None)
    longest = max((m for m in modes if m.startswith("chain")), key=lambda m: int(m[5:]), default=None)
    P("NORM headline (means of the two runs of ours):")
    if marg:
        d_gpu = ours_val("dmk-default", marg, "gpu_us")
        d_wall = ours_val("dmk-default", marg, "wall_us")
        P(f"NORM   ours dmk-default:  in-encoder marginal gpu {f(d_gpu)} us, wall {f(d_wall)} us per call; "
          f"{longest} gpu {f(ours_val('dmk-default', longest, 'gpu_us'))}, single wall {f(ours_val('dmk-default', 'single', 'wall_us'))}; "
          f"profiled median {f(ours_val('dmk-default', 'profiled', 'median_us'))}")
        P(f"NORM   ours dmk-fast-exact: marginal gpu {f(ours_val('dmk-fast-exact', marg, 'gpu_us'))} us")
        for fl in ("floor-empty", "floor-copy"):
            P(f"NORM   {fl}: marginal gpu {f(ours_val(fl, marg, 'gpu_us'))} us; profiled median {f(ours_val(fl, 'profiled', 'median_us'))}")
        best = None
        for a in arms:
            if a.startswith("hand-"):
                v = ours_val(a, marg, "gpu_us")
                P(f"NORM   {a} (same bits as dmk-default): marginal gpu {f(v)} us"
                  + (f", saves {f(d_gpu - v)} us per call ({f(65 * (d_gpu - v), 6, 1)} us per token at 65 norms)" if v is not None and d_gpu is not None else ""))
                if v is not None and (best is None or v < best[1]):
                    best = (a, v)
        lf = lm.get(("fork", "fused", "marginal"))
        ls = lm.get(("stock", "fused", "marginal"))
        if lf and d_gpu is not None:
            P(f"NORM   llama fused marginal: fork {f(lf['us_per_norm'])}, stock {f(ls and ls['us_per_norm'])} us per norm; "
              f"ours dmk-default / llama fork = {f(d_gpu / lf['us_per_norm'], 5, 2)} (gpu marginal against wall marginal)")
            if best:
                P(f"NORM   best bit-identical prototype {best[0]} / llama fork = {f(best[1] / lf['us_per_norm'], 5, 2)}")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: summarize.py OUT_DIR")
    main(sys.argv[1])
