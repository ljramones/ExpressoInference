"""TFLOPS per cell for the W3 anchor results (Larry, 2026-12-10): causal FLOPs = 4*HD*H per query-key pair a causal
pass attends (rows are the last positions: row i of m attends n - m + i + 1 keys), and, for llama.cpp's harness, which
computes the whole m x n block (no causal skipping), also the work it actually does."""
import json, sys
HD, H = 128, 32
d = json.load(open(sys.argv[1]))
def causal(m, n): return (m * (n - m) + m * (m + 1) // 2) * 4 * HD * H
def full(m, n): return m * n * 4 * HD * H
impls = [k for k in ('ours', 'fork', 'stock', 'mlx', 'ours-again') if k in d]
cells = list(d['ours']['cells'])
print('| cell (rows:keys) | ' + ' | '.join(f'{i} µs / TFLOPS' for i in impls) + ' |')
print('|---|' + '---:|' * len(impls))
for c in cells:
    m, n = map(int, c.split(':'))
    row = []
    for i in impls:
        v = d[i]['cells'].get(c)
        if not v: row.append('–'); continue
        t = v['us'] * 1e-6
        tf = causal(m, n) / t / 1e12
        extra = f' ({full(m, n) / t / 1e12:.1f} done)' if i in ('fork', 'stock') else ''
        row.append(f"{v['us']:,.0f} / {tf:.1f}{extra}")
    print(f'| {c} | ' + ' | '.join(row) + ' |')
