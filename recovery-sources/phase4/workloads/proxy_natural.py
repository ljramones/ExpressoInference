#!/usr/bin/env python3
"""A proxy, not model output: how often the drafter proposes, and how often it is right, on natural text.

The token inventory (bench/fixtures/tokens-32k.csv: tokenized DynamisGPU documentation) stands in for a prompt and its
continuation: each window takes the first D tokens as the prompt and the next 128 inventory tokens as if they were the
model's output, and replays the drafter (drafter_sim.py, unpipelined) over them for several n-gram ranges. A model's
own continuation differs from the document's, so these figures only indicate how often each n-gram floor matches on
this kind of text; they are not workload properties and decide nothing.

Usage: proxy_natural.py --tokens CSV > proxy-natural-text.md
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter_sim as ds  # noqa: E402
from build_workloads import TOKENS_SHA, read_inventory, sha256_file  # noqa: E402

CONFIGS = [ds.Config(7, 1, 3), ds.Config(7, 2, 3), ds.Config(7, 3, 3), ds.Config(7, 4, 4), ds.Config(15, 8, 8)]
WINDOWS = [4096, 8192, 12288, 16384, 20480, 24576, 28672, 32640]
N = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', required=True)
    a = ap.parse_args()
    if sha256_file(a.tokens) != TOKENS_SHA:
        sys.exit('not the pinned token inventory')
    inv = read_inventory(a.tokens)
    print('# Proxy: the drafter on natural text (documentation), not model output\n')
    print(__doc__.split('\n\n')[1].replace('\n', ' ') + '\n')
    print(f'Windows: prompt = inventory[0:D], "output" = inventory[D:D+{N}], D in {WINDOWS}. Totals over all '
          f'windows; consultations exclude the last token of each window (no draft possible).\n')
    print('| Drafter | Consultations | With a proposal | Verify passes with a = 0 | Accepted / drafted | Tokens per verify pass |')
    print('|---|---:|---:|---:|---:|---:|')
    for cfg in CONFIGS:
        cons = prop = rej = acc = dr = passes = 0
        for d in WINDOWS:
            out = inv[d:d + N]
            sim = ds.simulate(inv[:d], out, len(out), cfg, False)
            c = sim['consultations']
            n = sum(v for k, v in c.items() if k != 'limit')
            cons += n
            prop += c.get('verify', 0)
            rej += sim['verify_immediate_rejections']
            acc += sim['stats']['accepted']
            dr += sim['stats']['drafted']
            passes += sim['stats']['verifyPasses']
        print(f'| {cfg!r} | {cons} | {prop} ({prop / cons:.0%}) | {rej} ({rej / passes:.0%} of passes) | '
              f'{acc}/{dr} ({acc / dr:.0%}) | {(acc + passes) / passes:.2f} |' if passes else
              f'| {cfg!r} | {cons} | 0 | - | - | - |')


if __name__ == '__main__':
    main()
