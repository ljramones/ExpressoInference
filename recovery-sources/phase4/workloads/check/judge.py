#!/usr/bin/env python3
"""Judges one workload's untimed property check (WorkloadCheck's check.json) against the workload's pinned files.

Fails closed (exit 2, INVALID) when: the check is incomplete or names another prompt; a speculative run's tokens differ
from plain generation's (that is a bits failure, reported as such); or the replay of the drafter over plain
generation's tokens (drafter_sim.py) gives counters other than the engine's for any run (verifyPasses, drafted,
accepted; and the steps submitted ahead for pipelined runs), because then the replay's per-step classes can't be used.

Otherwise it evaluates the workload's property under the property config (--config, default 7:3:3) and reports, for
every run, the classes the engine doesn't count itself: no-match consultations, proposals dropped because a step was in
flight, verify passes with immediate rejection, partial and full acceptance.

The thresholds marked PROPOSED are for the maintainer to confirm or change before the check is run (registration
open points); the defaults below are the proposals.

Usage: judge.py CHECK_DIR WORKLOAD_DIR [--config K:LO:HI]     (exit 0 PASS, 1 FAIL, 2 INVALID)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import drafter_sim as ds  # noqa: E402

# PROPOSED thresholds (registration open points)
W1_MIN_TOKENS_PER_VERIFY = 4.0      # committed tokens per verify pass
W1_MIN_ACCEPTANCE = 0.50            # accepted / drafted
W3_MIN_IMMEDIATE_REJECTION = 0.95   # verify passes with a = 0, of all verify passes
W3_MAX_NO_MATCH = 0                 # consultations without a proposal (the generation's last token excluded)
W4_MIN_TRANSITIONS = 4              # A->R and R->A transitions each, within one response


def ids(path):
    return [int(x) for x in Path(path).read_text().split()]


def transitions(pattern):
    runs = [c for c in pattern if c in 'AR']
    ar = sum(1 for x, y in zip(runs, runs[1:]) if x == 'A' and y == 'R')
    ra = sum(1 for x, y in zip(runs, runs[1:]) if x == 'R' and y == 'A')
    return ar, ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('check_dir')
    ap.add_argument('workload_dir')
    ap.add_argument('--config', default='7:3:3')
    a = ap.parse_args()
    wd = Path(a.workload_dir)
    rec = json.loads((wd / 'record.json').read_text())
    prompt, expected = ids(wd / 'prompt-ids.txt'), ids(wd / 'expected-ids.txt')
    out = {'workload': rec['workload'], 'depth': rec['depth'], 'property_config': a.config, 'problems': []}

    def invalid(why):
        out['problems'].append(why)
        out['verdict'] = 'INVALID'
        finish(out, Path(a.check_dir), 2)

    chk_path = Path(a.check_dir) / 'check.json'
    if not chk_path.is_file():
        invalid('no check.json')
    chk = json.loads(chk_path.read_text())
    if chk.get('prompt_ids_sha256') != rec['prompt_ids_sha256']:
        invalid('check.json names another prompt')
    if chk.get('temperature') != 0:
        invalid('the check must be greedy')
    plain, n_new = chk['plain_tokens'], chk['ngen']
    out['plain_n'] = len(plain)
    out['plain_eog'] = chk['plain_eog']
    out['plain_reaches_ngen'] = len(plain) == n_new
    fid = sum(1 for x, y in zip(plain, expected) if x == y)
    first_diff = next((i for i, (x, y) in enumerate(zip(plain, expected)) if x != y), None)
    out['expected_match'] = dict(equal_positions=fid, of=len(plain), first_difference=first_diff)
    if not chk.get('all_identical'):
        invalid('BITS: a speculative run differs from plain generation')
    capacity = len(prompt) + n_new + 64
    runs, star = [], None
    for run in chk['runs']:
        cfg = ds.Config(*run['config'])
        sim = ds.simulate(prompt, plain, n_new, cfg, run['pipelined'], capacity)
        engine = {k: run[k] for k in ('verifyPasses', 'drafted', 'accepted')}
        agree = sim['stats'] == engine and (not run['pipelined'] or sim['ahead_steps'] == run['ahead_steps'])
        row = dict(config=repr(cfg), pipelined=run['pipelined'], engine=engine, engine_ahead=run['ahead_steps'],
                   replay=sim['stats'], replay_ahead=sim['ahead_steps'], replay_agrees=agree,
                   consultations=sim['consultations'], immediate_rejections=sim['verify_immediate_rejections'],
                   partial=sim['verify_partial'], full=sim['verify_full_acceptances'],
                   acceptance_rate=sim['acceptance_rate'], tokens_per_verify=sim['tokens_per_verify'],
                   pattern=ds.verify_pattern(sim))
        runs.append(row)
        if not agree:
            out['runs'] = runs
            invalid(f'replay counters differ from the engine for {cfg!r} pipelined={run["pipelined"]}')
        if ':'.join(map(str, run['config'])) == a.config:
            star = star or {}
            star['pipelined' if run['pipelined'] else 'unpipelined'] = row
    out['runs'] = runs
    if not star or len(star) != 2:
        invalid(f'the check has no pipelined and unpipelined runs of the property config {a.config}')
    if not out['plain_reaches_ngen']:
        out['problems'].append(f'plain generation stopped at {len(plain)} of {n_new} tokens (an end-of-generation token): '
                               'a fixed-count throughput comparison needs all of them')
    # the property
    w = rec['workload']
    ok = True
    checks = []
    for mode, row in star.items():
        c = row['consultations']
        proposals = row['replay']['verifyPasses'] + c.get('suppressed-in-flight', 0)
        if w == 'w1-high-acceptance':
            tpv, acc = row['tokens_per_verify'] or 0, row['acceptance_rate'] or 0
            good = tpv >= W1_MIN_TOKENS_PER_VERIFY and acc >= W1_MIN_ACCEPTANCE
            checks.append(f'{mode}: tokens per verify {tpv:.2f} (>= {W1_MIN_TOKENS_PER_VERIFY}), acceptance {acc:.3f} '
                          f'(>= {W1_MIN_ACCEPTANCE}): {"ok" if good else "NO"}')
        elif w == 'w2-no-match':
            good = proposals == 0 and row['engine']['verifyPasses'] == 0
            if mode == 'pipelined':
                good &= row['engine_ahead'] == chk['plain_ahead_steps']
            checks.append(f'{mode}: proposals {proposals} (= 0), engine verify passes {row["engine"]["verifyPasses"]} (= 0)'
                          + (f', steps ahead {row["engine_ahead"]} (= plain {chk["plain_ahead_steps"]})' if mode == 'pipelined' else '')
                          + f': {"ok" if good else "NO"}')
        elif w == 'w3-immediate-rejection':
            v = row['replay']['verifyPasses']
            frac = row['immediate_rejections'] / v if v else 0
            nm = c.get('no-match', 0)
            good = v > 0 and frac >= W3_MIN_IMMEDIATE_REJECTION and nm <= W3_MAX_NO_MATCH
            checks.append(f'{mode}: verify passes {v}, immediate rejection {frac:.3f} (>= {W3_MIN_IMMEDIATE_REJECTION}), '
                          f'no-match consultations {nm} (<= {W3_MAX_NO_MATCH}): {"ok" if good else "NO"}')
        elif w == 'w4-alternating':
            ar, ra = transitions(row['pattern'])
            good = ar >= W4_MIN_TRANSITIONS and ra >= W4_MIN_TRANSITIONS
            checks.append(f'{mode}: A->R {ar}, R->A {ra} (each >= {W4_MIN_TRANSITIONS}); pattern {row["pattern"]}: '
                          f'{"ok" if good else "NO"}')
        else:
            invalid(f'unknown workload {w}')
        ok &= good
    out['property_checks'] = checks
    if rec['workload'] == 'w4-alternating' and fid == len(plain):
        pred = rec['predicted'].get(f'k{a.config.replace(":", "-n", 1).replace(":", "..")}-pipelined')
        out['matches_constructed_pattern'] = bool(pred) and pred['verify_pattern'] == star['pipelined']['pattern']
    out['verdict'] = 'PASS' if ok else 'FAIL'
    finish(out, Path(a.check_dir), 0 if ok else 1)


def finish(out, d, code):
    (d / 'verdict.json').write_text(json.dumps(out, indent=1) + '\n')
    lines = [f"# {out['workload']} at {out['depth']}: {out['verdict']}", '']
    lines += [f'- {p}' for p in out.get('problems', [])]
    lines += [f'- {c}' for c in out.get('property_checks', [])]
    if 'expected_match' in out:
        m = out['expected_match']
        lines.append(f"- plain output = expected continuation at {m['equal_positions']} of {m['of']} positions "
                     f"(first difference: {m['first_difference']})")
    for r in out.get('runs', []):
        lines.append(f"- {r['config']} {'pipelined' if r['pipelined'] else 'unpipelined'}: engine {r['engine']}, "
                     f"replay agrees {r['replay_agrees']}; consultations {r['consultations']}; immediate rejections "
                     f"{r['immediate_rejections']}, partial {r['partial']}, full {r['full']}")
    (d / 'verdict.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    sys.exit(code)


if __name__ == '__main__':
    main()
