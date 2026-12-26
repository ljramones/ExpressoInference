"""Summary of W7-3 (w7-3-step.py): published 0.2.0 (v020) against PR #5 (pr5) at 4K and 32K on the 32K protocol.

Per depth: per-pair values and ratios (v020/pr5) with each run's flip state, medians and ranges per arm, the median pair
ratio and the ratio of medians, the verdict at +-1.6% (5 pairs per arm; 32K protocol sizing), the prompt bars, and the
flip-state counts. The flip-state rule is w7-3-step.py's (flip_state, fast_levels), applied with the fast levels from
every run of the campaign. usage: w7-3-summarize.py OUT
"""
import importlib.util, json, statistics, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location('w73', Path(__file__).with_name('w7-3-step.py'))
w73 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w73)

TOL = 0.016                                  # 5 processes per arm (32K protocol, 2026-12-09)
PROMPT_BAR = {4096: 687.0, 32768: 450.0}     # 4K: PR #5's prompt figure; 32K: the W3 target (TTFT <= 73 s)
PR5_RECORD = {4096: dict(decode=61.5, prompt=687.0), 32768: dict(decode=38.0, prompt=381.6)}   # bench/results/2026-12-09-m4max

out = Path(sys.argv[1])
d = json.loads((out / 'runs.json').read_text())
every = d.get('every_run') or (d['rows'] + d['rejected'])
levels = w73.fast_levels(every)
state = lambda r: w73.flip_state(r, levels)
rows = d['rows']
med = statistics.median


def fmt(v, p=2):
    return '-' if v is None else f'{v:.{p}f}'


lines = [f"# W7-3: published 0.2.0 (v020) vs PR #5 (pr5), {out.name}", '',
         f"Warm-up rounds: {d['warmups']}",
         f"Rejected and repeated: {len(d['rejected'])} " + str([f"{r['arm']}@{r['depth']} {r['slot']}: " + ', '.join(r.get('invalid', [])) for r in d['rejected']]), '']
verdicts, prompt_lines, flip_lines = [], [], []
for depth in sorted({r['depth'] for r in rows}):
    at = [r for r in rows if r['depth'] == depth]
    rounds = sorted({r['round'] for r in at})
    by = {(r['arm'], r['round']): r for r in at}
    pairs = [n for n in rounds if all((a, n) in by and not by[(a, n)]['invalid'] for a in ('pr5', 'v020'))]
    lv = {a: levels.get((a, depth), {}) for a in ('pr5', 'v020')}
    lines += [f'## {depth} tokens', '',
              'Fast levels L (flip rule): ' + '; '.join(f"{a}: decode {fmt(lv[a].get('decode'))}, generate() {fmt(lv[a].get('generation'))}, "
                                                        f"canary {fmt(lv[a].get('canary'), 0)} us" for a in ('pr5', 'v020')), '',
              '| Pair | Order | pr5 decode | v020 decode | Ratio | pr5 prompt | v020 prompt | Ratio | v020 generate() | pr5 state | v020 state | Pair state |',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for n in rounds:
        p, v = by.get(('pr5', n)), by.get(('v020', n))
        if not p or not v:
            continue
        sp, sv = state(p), state(v)
        ok = n in pairs
        rd = v['decode_tok_s'] / p['decode_tok_s'] if ok else None
        rp = v['prompt_tok_s'] / p['prompt_tok_s'] if ok else None
        lines.append(f"| {n}{'' if ok else ' (invalid)'} | {'pr5, v020' if n % 2 == 0 else 'v020, pr5'} | {fmt(p['decode_tok_s'])} | {fmt(v['decode_tok_s'])} | "
                     f"{fmt(rd, 4)} | {fmt(p['prompt_tok_s'], 1)} | {fmt(v['prompt_tok_s'], 1)} | {fmt(rp, 4)} | {fmt(v.get('generation_tok_s'))} | "
                     f"{sp[0]} ({sp[1]}) | {sv[0]} ({sv[1]}) | {sp[0]}{sv[0]} |")
    if not pairs:
        verdicts.append(f'{depth}: no valid pair')
        continue
    P = {a: [by[(a, n)] for n in pairs] for a in ('pr5', 'v020')}
    lines += ['', '| Metric | pr5 median (range, spread) | v020 median (range, spread) | Median pair ratio (range) | Ratio of medians | Pairs |',
              '|---|---|---|---|---:|---:|']
    cells = [('decode() tok/s, logits read back (gate)', 'decode_tok_s'), ('prompt tok/s', 'prompt_tok_s'),
             ('generate() tok/s (v020: device sampler, figure of record; pr5: CPU sampler, not comparable)', 'generation_tok_s')]
    for name, key in cells:
        vals = {a: [r[key] for r in P[a] if r.get(key)] for a in P}
        if not vals['pr5'] or not vals['v020']:
            continue
        rng = {a: f"{med(vals[a]):.2f} ({min(vals[a]):.2f}-{max(vals[a]):.2f}, {max(vals[a]) / min(vals[a]) - 1:.2%})" for a in vals}
        if key == 'generation_tok_s':
            lines.append(f"| {name} | {rng['pr5']} | {rng['v020']} | not compared | - | {len(pairs)} |")
            continue
        ratios = [by[('v020', n)][key] / by[('pr5', n)][key] for n in pairs]
        lines.append(f"| {name} | {rng['pr5']} | {rng['v020']} | {med(ratios):.4f} ({min(ratios):.4f}-{max(ratios):.4f}) | "
                     f"{med(vals['v020']) / med(vals['pr5']):.4f} | {len(pairs)} |")
        if key == 'decode_tok_s':
            m = med(ratios)
            note = '' if len(pairs) >= 5 else f' (only {len(pairs)} valid pairs: the +-1.6% sizing assumes 5)'
            verdicts.append(f"{depth}: decode() v020/pr5 median pair ratio {m:.4f} (range {min(ratios):.4f}-{max(ratios):.4f}, "
                            f"ratio of medians {med(vals['v020']) / med(vals['pr5']):.4f}) -> "
                            f"{'PASS: no slower than PR #5' if m >= 1 - TOL else 'FAIL: slower than PR #5'} at +-{TOL:.1%}{note}")
            same = [by[('v020', n)][key] / by[('pr5', n)][key] for n in pairs if state(by[('pr5', n)])[0] == state(by[('v020', n)])[0]]
            if same:
                verdicts.append(f"{depth}:   same-state pairs only (diagnostic): {len(same)} pairs, median {med(same):.4f} ({min(same):.4f}-{max(same):.4f})")
    # PR #5 record check (the pr5 arm should reproduce Phase 1's figures)
    rec = PR5_RECORD[depth]
    lines.append(f"\npr5 arm vs PR #5's record: decode {med([r['decode_tok_s'] for r in P['pr5']]):.2f} (record {rec['decode']}), "
                 f"prompt {med([r['prompt_tok_s'] for r in P['pr5']]):.1f} (record {rec['prompt']})")
    pv = [r['prompt_tok_s'] for r in P['v020']]
    ttft = [r['prompt_wall_ms'] / 1000 for r in P['v020'] if r.get('prompt_wall_ms')]
    bar = PROMPT_BAR[depth]
    prompt_lines.append(f"{depth}: v020 prompt median {med(pv):.1f} tok/s (min {min(pv):.1f}; {sum(x < bar for x in pv)} of {len(pv)} below) "
                        f"vs bar >= {bar:.0f} -> {'PASS' if med(pv) >= bar else 'FAIL'}"
                        + (f"; TTFT median {med(ttft):.1f} s (max {max(ttft):.1f})" + (' vs <= 73 s' if depth == 32768 else '') if ttft else ''))
    # flip-state counts: valid paired runs, and every run at this depth (warm-ups, retries and rejects included)
    for label, group in (('paired runs', [r for a in P for r in P[a]]), ('every run', [r for r in every if r['depth'] == depth])):
        counts = {a: {s: sum(state(r)[0] == s for r in group if r['arm'] == a) for s in 'FSM?'} for a in ('pr5', 'v020')}
        flip_lines.append(f"{depth} {label}: " + '; '.join(f"{a} F {c['F']}, S {c['S']}, M {c['M']}" + (f", ? {c['?']}" if c['?'] else '')
                                                         for a, c in counts.items()))
    pc = {}
    for n in pairs:
        k = state(by[('pr5', n)])[0] + state(by[('v020', n)])[0]
        pc[k] = pc.get(k, 0) + 1
    flip_lines.append(f"{depth} pair states (pr5 then v020): {pc}")
    lines.append('')

lines += ['## Verdict: default-mode decode no slower than PR #5 (decode(), logits read back)', ''] + verdicts
lines += ['', '## Prompt bars (v020): 4K >= 687 tok/s, 32K >= 450 tok/s (TTFT <= 73 s)', ''] + prompt_lines
lines += ['', '## Flip states (F fast, S slow, M mixed within the run; rule in w7-3-step.py)', ''] + flip_lines
text = '\n'.join(lines)
print(text)
(out / 'summary.md').write_text(text + '\n')
