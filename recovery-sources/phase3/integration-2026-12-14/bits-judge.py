"""Judge one bits gate run (phase3/bits-gate-flags.sh) from its own comparison lines and an independent comparison of
every file (Phase 3 integration, 2026-12-14). Fails closed.

Required: the queue.log's pinned-manifest line with exit 0, its "JVM flags:" line naming exactly FLAGS (or "none"), exactly
four comparison lines (default/fast-exact x 4k/32k) each with checkpoint exit 0 and different 0, their identical counts
summing to EXPECT (28), and "bits gate: PASS". Independently: every logits-*.f32 of the four frozen captures has a
byte-identical file in the run's output (missing = failure), EXPECT files in all.

Usage: bits-judge.py OUT_DIR FLAGS [EXPECT]
"""
import re
import sys
from pathlib import Path

FIX = Path.home() / 'actions-runner/fixtures/expresso'


def main():
    out, flags = Path(sys.argv[1]), sys.argv[2].strip()
    expect = int(sys.argv[3]) if len(sys.argv) > 3 else 28
    fails = []
    log = out / 'queue.log'
    if not log.is_file() or log.stat().st_size == 0:
        print(f'failed: no queue.log in {out}')
        print('BITS FAIL: 1')
        return 1
    text = log.read_text(errors='replace')
    lines = text.splitlines()
    if not re.search(r'pinned kernel jar shader manifest: exit 0$', text, re.M):
        fails.append('no "shader manifest: exit 0" line')
    m = re.search(r'engine build: exit (\d+); JVM flags: (.*)$', text, re.M)
    if not m or m.group(1) != '0':
        fails.append(f'engine build line missing or failed: {m.group(0) if m else None}')
    elif m.group(2).strip() != (flags or 'none'):
        fails.append(f'JVM flags {m.group(2).strip()!r} are not {flags or "none"!r}')
    cmp = [re.search(r'(default|fast-exact) (4k|32k): checkpoint exit (\d+); vs (\S+): identical (\d+), different (\d+)$', l) for l in lines]
    cmp = [c for c in cmp if c]
    if sorted((c.group(1), c.group(2)) for c in cmp) != sorted((a, b) for a in ('default', 'fast-exact') for b in ('4k', '32k')):
        fails.append(f'{len(cmp)} comparison lines, not one per mode and depth')
    same = sum(int(c.group(5)) for c in cmp)
    diff = sum(int(c.group(6)) for c in cmp)
    for c in cmp:
        if c.group(3) != '0':
            fails.append(f'{c.group(1)} {c.group(2)}: checkpoint exit {c.group(3)}')
    if same != expect or diff != 0:
        fails.append(f'gate lines: identical {same}, different {diff} (want {expect}, 0)')
    if not re.search(r'bits gate: PASS$', text, re.M):
        fails.append('no "bits gate: PASS" line')
    if 'MISSING INPUT' in text:
        fails.append('MISSING INPUT in the log')
    # independent comparison
    n = ok = 0
    for mode in ('default', 'fast-exact'):
        for d in ('4k', '32k'):
            cap = FIX / f'{d}-engine-v2{"-fast-exact" if mode == "fast-exact" else ""}'
            files = sorted(cap.glob('logits-*.f32'))
            if not files:
                fails.append(f'MISSING INPUT: no captures in {cap}')
            for f in files:
                n += 1
                g = out / f'{mode}-{d}' / f.name
                if not g.is_file():
                    fails.append(f'missing output {g}')
                elif g.read_bytes() == f.read_bytes():
                    ok += 1
                else:
                    fails.append(f'differs: {g}')
    if n != expect:
        fails.append(f'{n} capture files, not {expect}')
    print(f'gate lines: identical {same}, different {diff}; independent: {ok} of {n} files byte-identical; flags: {flags or "none"}')
    for c in cmp:
        print('  ' + c.group(0))
    for f in fails:
        print(f'failed: {f}')
    print(f'BITS PASS ({ok}/{n})' if not fails else f'BITS FAIL: {len(fails)}')
    return 0 if not fails else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print(f'failed: bits-judge.py error: {e!r}')
        print('BITS FAIL: 1')
        sys.exit(1)
