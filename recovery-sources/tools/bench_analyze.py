"""Summarize paired campaign runs: medians per arm, % change, control variation, ABBA pair wins and output parity.

    python3 tools/bench_analyze.py CAMPAIGN_DIR [CAMPAIGN_DIR ...] > summary.md   (also writes CAMPAIGN_DIR/analysis.json)
"""
import csv, json, statistics, sys
from pathlib import Path


def per_run(workload, run_dir):
    d = Path(run_dir)
    if workload.startswith('prefill512'):
        rows = [r for r in csv.DictReader((d / 'prefill512.csv').open()) if r['phase'] == 'timed']
        ns = statistics.median(int(r['wall_ns']) for r in rows)
        hashes = {r['logits_sha256'] for r in rows}
        return {'prefill_tok_s': 512e9 / ns, 'prefill_ms_per_token': ns / 512 / 1e6, 'hashes': sorted(hashes)}
    s = json.loads((d / 'summary.json').read_text())
    pre = list(csv.DictReader((d / 'prefill.csv').open()))[0]
    agreement = json.loads((d / 'agreement.json').read_text())
    return {'decode_tok_s': s['tok_s'], 'decode_ms_per_token': s['mean_ms'],
            'prefix_tokens': int(pre['tokens']), 'prefix_s': int(pre['wall_ns']) / 1e9,
            'prefix_tok_s': int(pre['tokens']) * 1e9 / int(pre['wall_ns']),
            'generation_tok_s': s['generation']['tok_s'],
            # at least one gated position, and every gated one passed: an empty agreement.json is not a pass (2026-12-14)
            'native_gates_passed': any('passed' in v for v in agreement.values())
                                   and all(v['passed'] for v in agreement.values() if 'passed' in v),
            'native_positions': len([v for v in agreement.values() if 'passed' in v]),
            'runner_bit_identical': [v['runner_bit_identical'] for v in agreement.values() if 'runner_bit_identical' in v],
            'hashes': [agreement[k]['result_sha256'] for k in sorted(agreement, key=int)]}


def summarize(campaign):
    runs = [json.loads(l) for l in (Path(campaign) / 'runs.jsonl').read_text().splitlines()]
    result = {}
    for workload in dict.fromkeys(r['workload'] for r in runs):
        rows = [r for r in runs if r['workload'] == workload]
        # a record without its validity flag is not valid (guards fail closed, 2026-12-14)
        failed = [r for r in rows if r['exit'] != 0 or r.get('valid') is not True]
        data = {r['index']: dict(arm=r['arm'], **per_run(workload, r['dir'])) for r in rows if r['exit'] == 0 and r.get('valid') is True}
        if not data:
            sys.exit(f'{campaign} {workload}: no valid run (a record without a valid flag counts as invalid)')
        metrics = [k for k in next(iter(data.values())) if k.endswith(('tok_s', 'per_token', '_s')) and k != 'arm']
        table = {}
        for m in metrics:
            a = [v[m] for v in data.values() if v['arm'] == 'A']
            b = [v[m] for v in data.values() if v['arm'] == 'B']
            ma, mb = statistics.median(a), statistics.median(b)
            higher_better = m.endswith('tok_s')
            pairs = [(1, 2), (4, 3), (5, 6), (8, 7)]
            wins = sum(1 for ia, ib in pairs if ia in data and ib in data
                       and ((data[ib][m] > data[ia][m]) if higher_better else (data[ib][m] < data[ia][m])))
            spread = (max(a) - min(a)) / ma * 100
            change = (mb - ma) / ma * 100
            table[m] = dict(control_median=ma, split_median=mb, change_pct=change, control_min=min(a), control_max=max(a),
                            control_spread_pct=spread, split_wins_of_pairs=f'{wins}/4',
                            within_control_variation=abs(change) <= spread, n_control=len(a), n_split=len(b))
        parity = {}
        if workload.startswith('prefill512'):
            parity['distinct_logit_hashes_across_all_runs'] = sorted({h for v in data.values() for h in v['hashes']})
        else:
            parity['native_gates_passed_all_runs'] = all(v['native_gates_passed'] for v in data.values())
            parity['native_positions_per_run'] = sorted({v['native_positions'] for v in data.values()})
            bits = [x for v in data.values() for x in v['runner_bit_identical']]
            parity['runner_bit_identical'] = f'{sum(bits)}/{len(bits)} retained vectors equal the first control run byte for byte'
            parity['distinct_hash_sets'] = len({tuple(v['hashes']) for v in data.values()})
            parity['prefix_tokens'] = sorted({v['prefix_tokens'] for v in data.values()})
        result[workload] = dict(metrics=table, parity=parity, failed_runs=[r['dir'] for r in failed], runs=data)
    (Path(campaign) / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


for campaign in sys.argv[1:]:
    res = summarize(campaign)
    print(f'## {Path(campaign).name}\n')
    print('| Workload | Metric | Control median | Split median | Change | Control range (spread) | Split wins (ABBA pairs) | Within control variation |')
    print('|---|---|---:|---:|---:|---|---:|---|')
    for w, r in res.items():
        for m, t in r['metrics'].items():
            print(f"| {w} | {m} | {t['control_median']:.3f} | {t['split_median']:.3f} | {t['change_pct']:+.2f}% | "
                  f"{t['control_min']:.3f}-{t['control_max']:.3f} ({t['control_spread_pct']:.2f}%) | {t['split_wins_of_pairs']} | "
                  f"{'yes' if t['within_control_variation'] else 'NO'} |")
    print()
    for w, r in res.items():
        print(f'- **{w}** parity: {json.dumps(r["parity"])}; failed runs: {r["failed_runs"] or "none"}')
    print()
