"""Phase 2a W3 (c): whole-prompt projection (Larry, 2026-12-10).

A P-token prompt runs as 512-row chunks; chunk j attends keys 0 .. 512*j (causal). Per-chunk attention time is
interpolated linearly in the key count between the measured 512-row cells (512 .. 32768 keys) and summed over the chunks,
times 32 layers. The engine's measured prefill wall time (W2 campaign, 12 processes per depth, median) minus today's
summed attention gives the rest of the prefill, which the projection holds fixed:

    projected wall = (measured wall - 32 * sum(today)) + 32 * sum(candidate)

Gate: >= 450 tok/s at 32K, no regression at 4K (today 685 tok/s).

usage: project.py FORK_TXT [MLX_RESULTS_JSON ...]
  FORK_TXT: MlxAttentionForkProbe output ("<rows> rows <keys> keys | name us name us ... | ...")
  MLX_RESULTS_JSON: run_anchor.py results.json files whose 'mlx' / 'mlx-cold' cells are added as extra candidates
"""
import json, re, sys

MEASURED_WALL_S = {4096: 5.9765, 32768: 85.7023}   # W2 campaign medians (bench prefill, direct precision)
LAYERS, CHUNK = 32, 512

cands = {}
for line in open(sys.argv[1]):
    m = re.match(r'\s*512 rows\s+(\d+) keys \|(.*?)\|', line)
    if not m: continue
    keys = int(m[1])
    for name, us in re.findall(r'(\S+) ([\d.]+)', m[2]):
        cands.setdefault(name, {})[keys] = float(us)
for path in sys.argv[2:]:
    d = json.load(open(path))
    for tag in ('mlx', 'mlx-cold'):
        if tag in d:
            run = path.split('/')[-2]
            cands[f'MLX own harness, {tag.replace("mlx-", "")} ({run})' if tag != 'mlx' else f'MLX own harness, warm ({run})'] = \
                {int(c.split(':')[1]): v['us'] for c, v in d[tag]['cells'].items() if c.startswith('512:')}


def chunk_us(table, keys):
    pts = sorted(table)
    if keys in table: return table[keys]
    lo = max(k for k in pts if k < keys); hi = min(k for k in pts if k > keys)
    return table[lo] + (table[hi] - table[lo]) * (keys - lo) / (hi - lo)


def attention_s(table, prompt):
    return LAYERS * sum(chunk_us(table, CHUNK * j) for j in range(1, prompt // CHUNK + 1)) / 1e6


today = cands['today']
print('| candidate | 4K attention s | 4K prompt tok/s | 32K attention s | 32K prompt tok/s | gate |')
print('|---|---:|---:|---:|---:|---|')
for name, table in cands.items():
    row, ok = [], True
    for prompt in (4096, 32768):
        rest = MEASURED_WALL_S[prompt] - attention_s(today, prompt)
        att = attention_s(table, prompt)
        tps = prompt / (rest + att)
        row += [f'{att:.2f}', f'{tps:.0f}']
        if prompt == 32768: ok &= tps >= 450
        else: ok &= tps >= prompt / MEASURED_WALL_S[prompt] * 0.995
    print(f'| {name} | ' + ' | '.join(row) + f' | {"pass" if ok else "miss"} |')
rest32 = MEASURED_WALL_S[32768] - attention_s(today, 32768)
need = 32768 / 450 - rest32
print(f'\n32K: the rest of prefill is {rest32:.1f} s; >= 450 tok/s needs attention <= {need:.2f} s '
      f'({attention_s(today, 32768) / need:.2f}x faster than today\'s {attention_s(today, 32768):.2f} s).')
