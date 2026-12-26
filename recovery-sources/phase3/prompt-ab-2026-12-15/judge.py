"""Judge of the prompt ABBA (the maintainer, 2026-12-15, item 2). Rule registered before any data (README.md).

Inputs: OUT/runs.jsonl (one line per process: name, depth, method, arm, exit) and OUT/<name>.json (PromptAB's record).
Fails closed (exit 1, last line "PROMPT ABBA FAIL: ..."): a depth without exactly 16 processes; any process with a nonzero
exit, a missing or unparsed record, or no prompt time; prompt hashes that differ within a depth; a ttft run with no token.
Per depth, per method m: the pair ratios qualified / 2b of prompt_ms, from each ABBA block's two adjacent pairs (4 per
method), and the build ratio = median(qualified) / median(2b). Per depth, per build: the method ratio = median(ttft) /
median(bench).
  BUILD REGRESSION at a depth: for BOTH methods, the median pair ratio > 1.010 and every pair ratio > 1.000.
  NO BUILD DIFFERENCE at a depth: for both methods, the median pair ratio within 1.000 +/- 0.010, or pairs on both sides of
    1.000 (and not a regression).
  METHOD DIFFERENCE at a depth: for both builds, the method ratio > 1.010.
Last line: "PROMPT ABBA: <per depth: REGRESSION x.xxx | NO BUILD DIFFERENCE | BUILD MIXED> ; <METHOD DIFFERENCE x.xxx |
NO METHOD DIFFERENCE | METHOD MIXED>" (exit 0). The numbers are printed above it; the gate report quotes them.
"""
import json
import statistics as st
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
A, B = 'p3-2b', 'p3-final'
fails = []


def fail_now(msg):
    print(f'PROMPT ABBA FAIL: {msg}')
    sys.exit(1)


try:
    runs = [json.loads(l) for l in (OUT / 'runs.jsonl').read_text().splitlines() if l.strip()]
except Exception as e:  # noqa: BLE001
    fail_now(f'runs.jsonl missing or unparsed ({type(e).__name__})')
recs = {}
for r in runs:
    try:
        d = json.loads((OUT / f'{r["name"]}.json').read_text())
        log = (OUT / f'{r["name"]}.log').read_text()
    except Exception as e:  # noqa: BLE001
        fails.append(f'{r.get("name")}: record or log missing or unparsed ({type(e).__name__})')
        continue
    if r.get('exit') != 0 or 'PROMPTAB_COMPLETE' not in log:
        fails.append(f'{r["name"]}: exit {r.get("exit")}, complete line {"PROMPTAB_COMPLETE" in log}')
    if not isinstance(d.get('prompt_ms'), (int, float)) or d['prompt_ms'] <= 0:
        fails.append(f'{r["name"]}: no prompt time')
    if r['method'] == 'ttft' and not (isinstance(d.get('gen_tokens'), int) and d['gen_tokens'] >= 1):
        fails.append(f'{r["name"]}: no generated token')
    recs[r['name']] = (r, d)
depths = sorted({r['depth'] for r in runs})
for depth in depths:
    names = [n for n, (r, _) in recs.items() if r['depth'] == depth]
    if len([r for r in runs if r['depth'] == depth]) != 16:
        fails.append(f'{depth}: {len([r for r in runs if r["depth"] == depth])} processes, expected 16')
    shas = {recs[n][1].get('prompt_sha256') for n in names}
    if len(shas) != 1:
        fails.append(f'{depth}: prompt hashes differ ({len(shas)})')
if fails:
    for f in fails:
        print('FAIL: ' + f)
    fail_now(f'{len(fails)} finding(s)')

verdict = []
for depth in depths:
    seq = sorted((n for n, (r, _) in recs.items() if r['depth'] == depth))
    ms = {n: recs[n][1]['prompt_ms'] for n in seq}
    print(f'## {depth} tokens')
    method_ratio, build = {}, {}
    for m in ('bench', 'ttft'):
        ordered = [n for n in seq if recs[n][0]['method'] == m]   # 8: two ABBA blocks in run order
        blocks = [ordered[:4], ordered[4:]]
        pairs = []
        for b in blocks:
            for x, y in ((b[0], b[1]), (b[2], b[3])):
                qa = {recs[x][0]['arm']: ms[x], recs[y][0]['arm']: ms[y]}
                if set(qa) != {A, B}:
                    fail_now(f'{depth} {m}: a pair without both builds ({x}, {y})')
                pairs.append(qa[B] / qa[A])
        va = [ms[n] for n in ordered if recs[n][0]['arm'] == A]
        vb = [ms[n] for n in ordered if recs[n][0]['arm'] == B]
        med_pair = st.median(pairs)
        build[m] = (med_pair, pairs)
        for arm, v in ((A, va), (B, vb)):
            method_ratio.setdefault(arm, {})[m] = st.median(v)
        print(f'  {m}: 2b median {st.median(va):.1f} ms ({depth / st.median(va) * 1e3:.1f} tok/s; runs {", ".join(f"{x:.1f}" for x in va)}); '
              f'qualified median {st.median(vb):.1f} ms ({depth / st.median(vb) * 1e3:.1f} tok/s; runs {", ".join(f"{x:.1f}" for x in vb)})')
        print(f'      pair ratios qualified/2b: {", ".join(f"{p:.4f}" for p in pairs)}; median {med_pair:.4f}; '
              f'build ratio of medians {st.median(vb) / st.median(va):.4f}')
    for arm in (A, B):
        mr = method_ratio[arm]['ttft'] / method_ratio[arm]['bench']
        method_ratio[arm]['ratio'] = mr
        print(f'  method ratio ttft/bench, {arm}: {mr:.4f} ({method_ratio[arm]["ttft"] - method_ratio[arm]["bench"]:+.1f} ms)')
    for arm in (A, B):
        lt = [recs[n][1] for n in seq if recs[n][0]['arm'] == arm]
        print(f'  load, {arm}: open {st.median(x["open_ms"] for x in lt):.0f} ms, repack {st.median(x["load_repack_ms"] for x in lt):.0f}, '
              f'upload {st.median(x["load_upload_ms"] for x in lt):.0f}, total {st.median(x["load_total_ms"] for x in lt):.0f} (medians of {len(lt)})')
    reg = all(build[m][0] > 1.010 and all(p > 1.000 for p in build[m][1]) for m in build)
    same = all((abs(build[m][0] - 1) <= 0.010 or (min(build[m][1]) < 1 < max(build[m][1]))) for m in build)
    bv = f'REGRESSION {st.median([build[m][0] for m in build]):.3f}' if reg else ('NO BUILD DIFFERENCE' if same else 'BUILD MIXED')
    md = all(method_ratio[a]['ratio'] > 1.010 for a in (A, B))
    nm = all(abs(method_ratio[a]['ratio'] - 1) <= 0.010 for a in (A, B))
    mv = (f'METHOD DIFFERENCE {st.median([method_ratio[a]["ratio"] for a in (A, B)]):.3f}' if md
          else ('NO METHOD DIFFERENCE' if nm else 'METHOD MIXED'))
    print(f'  {depth}: {bv}; {mv}')
    verdict.append(f'{depth}: {bv}; {mv}')
    print()
print('PROMPT ABBA: ' + ' | '.join(verdict))
