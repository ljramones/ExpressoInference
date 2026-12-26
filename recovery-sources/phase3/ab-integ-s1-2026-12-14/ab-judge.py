"""A/B judge (Larry 2026-12-14 23:22, item 2c). Rule REGISTERED BY THE LEAD BEFORE ANY A/B DATA (23:28), with Larry's host-gap addition (23:35):

Per depth, the paired ratio r = integrated default / SKINNY arm, generate() tok/s (the ladder metric), one pair per round.
  - SLOWER BEYOND NOISE at a depth: (median r < 0.990 and every r < 1.000) or median r < 0.970.
  - Otherwise: within noise or faster.
Validity (fails closed): a pair counts only if both runs exist, exit 0, carry generation tok/s, have no `failed`, and the
display check clears both (display-check.md verdict "off"). Each depth needs at least 2 valid pairs, else A/B FAIL.
HOST GAP (Larry's addition to 2c, 23:35, registered before any A/B data): per valid run, gap = 1000 / generate() tok/s -
generate() GPU ms p50; per arm and depth the median over valid runs (a valid run without GPU ms p50 fails the A/B). If
median gap (integrated) - median gap (SKINNY) > 0.030 ms at either depth: no qualification, even if 2c passes; instead the
untimed JFR sample of the encode path on both arms. Also reported, not judged: the ladder summary's form (median wall -
median GPU).
Verdict (last line): "QUALIFY: WITHIN NOISE OR FASTER, HOST GAPS WITHIN 0.03 MS" (exit 0) -> the qualification may start;
"NO QUALIFICATION: <reasons>" (exit 2; reasons: "slower beyond noise at <depth>", "host gap +x.xxx ms at <depth>")
-> stop; "A/B FAIL: ..." (exit 1) -> stop. A host-gap reason is listed whenever it holds, with or without a 2c reason.
Also reported (not judged): per run the canary, GPU ms and host gap, and from clock.log the median GPU clock, GPU
temperature and thermal state over the run's interval.

Usage: ab-judge.py CAMPAIGN_DIR CLOCK_LOG
"""
import json
import re
import statistics as st
import sys
from datetime import datetime, timedelta
from pathlib import Path

camp, clock = Path(sys.argv[1]), Path(sys.argv[2])
INTEG, SKINNY = 'integrated default (p3-integ)', 'SKINNY (p3-s1 +skinny1, the 11:46 ladder arm)'
fails = []


def die(msg):
    print('A/B FAIL: ' + msg)
    sys.exit(1)


try:
    rows = [json.loads(l) for l in (camp / 'runs.jsonl').read_text().splitlines() if l.strip()]
except Exception as e:  # noqa: BLE001
    die(f'runs.jsonl missing or unparsed ({type(e).__name__})')
try:
    md = (camp / 'display-check.md').read_text()
except Exception as e:  # noqa: BLE001
    die(f'display-check.md missing ({type(e).__name__})')
display = {}
for m in re.finditer(r'^\| (\d+) \| (\w+) \| [^|]+ \| \d+ \| [\d:]+ \| \d+ \| [\d.]+ \| (\w+) \|', md, re.M):
    display[int(m.group(1))] = m.group(3)

clk = []
if clock.is_file():
    for line in clock.read_text().splitlines():
        p = line.split()
        if len(p) >= 9 and re.fullmatch(r'\d\d:\d\d:\d\d', p[0]):
            clk.append(p)


def clock_over(start, seconds):
    t0 = datetime.strptime(start, '%Y-%m-%dT%H:%M:%S%z')
    a, b = t0.strftime('%H:%M:%S'), (t0 + timedelta(seconds=seconds)).strftime('%H:%M:%S')
    s = [p for p in clk if a <= p[0] <= b]

    def med(i):
        v = [float(p[i]) for p in s if re.fullmatch(r'[\d.]+', p[i])]
        return f'{st.median(v):.0f}' if v else '-'
    return f'{len(s)} samples, GPU {med(1)} MHz, GPU {med(4)} C, CPU {med(5)} C, thermal {sorted({p[8] for p in s}) or "-"}'


valid, gpu_of = {}, {}
print('| n | depth | round | arm | tok/s | GPU ms p50 | canary | display | clock over the run |')
print('|---:|---:|---:|---|---:|---:|---|---|---|')
for r in rows:
    if r.get('kind') != 'run':
        continue
    ok = (r.get('exit') == 0 and not r.get('failed') and isinstance(r.get('generation_tok_s'), (int, float))
          and display.get(r.get('n')) == 'off')
    gen = r.get('generation') or {}
    if ok:
        if not isinstance(gen.get('gpu_ms_p50'), (int, float)):
            die(f'run {r.get("n")}: valid but no generate() GPU ms p50 (the host gap needs it)')
        gpu_of[(r['depth'], r['round'], r['arm_name'])] = gen['gpu_ms_p50']
    print(f'| {r.get("n")} | {r.get("depth")} | {r.get("round")} | {r.get("arm_name")} | {r.get("generation_tok_s")} | '
          f'{gen.get("gpu_ms_p50")} | {r.get("canary_us")} | {display.get(r.get("n"), "missing")} | '
          f'{clock_over(r["started"], r.get("seconds") or 0) if r.get("started") else "-"} |')
    if ok:
        valid[(r['depth'], r['round'], r['arm_name'])] = r['generation_tok_s']
print()
verdicts, gap_reasons = [], []
print('Host gap (wall - GPU per step, ms): per arm, the median over valid runs of (1000 / tok/s - GPU ms p50); the summary form in brackets')
for depth in (4096, 32768):
    g = {}
    for arm in (INTEG, SKINNY):
        keys = [k for k in valid if k[0] == depth and k[2] == arm]
        if not keys:
            die(f'{depth}: no valid run of {arm}')
        per_run = st.median(1000 / valid[k] - gpu_of[k] for k in keys)
        summary_form = st.median(1000 / valid[k] for k in keys) - st.median(gpu_of[k] for k in keys)
        g[arm] = per_run
        print(f'  {depth} {arm}: {per_run:.3f} ms ({summary_form:.3f}); runs {len(keys)}')
    d = g[INTEG] - g[SKINNY]
    print(f'  {depth}: integrated - SKINNY = {d:+.3f} ms -> ' + ('MORE THAN 0.030' if d > 0.030 else 'within 0.030'))
    if d > 0.030:
        gap_reasons.append(f'host gap {d:+.3f} ms at {depth}')
print()
for depth in (4096, 32768):
    rounds = sorted({k[1] for k in valid if k[0] == depth})
    ratios = [valid[(depth, k, INTEG)] / valid[(depth, k, SKINNY)] for k in rounds
              if (depth, k, INTEG) in valid and (depth, k, SKINNY) in valid]
    if len(ratios) < 2:
        die(f'{depth}: {len(ratios)} valid pairs, at least 2 needed')
    med = st.median(ratios)
    slower = (med < 0.990 and all(x < 1.000 for x in ratios)) or med < 0.970
    i_med = st.median([v for k, v in valid.items() if k[0] == depth and k[2] == INTEG])
    s_med = st.median([v for k, v in valid.items() if k[0] == depth and k[2] == SKINNY])
    print(f'{depth}: integrated {i_med:.2f}, SKINNY {s_med:.2f} tok/s (medians); paired ratios '
          f'{", ".join(f"{x:.4f}" for x in ratios)}; median {med:.4f} -> ' + ('SLOWER BEYOND NOISE' if slower else 'within noise or faster'))
    if slower:
        verdicts.append(str(depth))
reasons = [f'slower beyond noise at {d}' for d in verdicts] + gap_reasons
if reasons:
    print('NO QUALIFICATION: ' + '; '.join(reasons))
    sys.exit(2)
print('QUALIFY: WITHIN NOISE OR FASTER, HOST GAPS WITHIN 0.03 MS')
sys.exit(0)
