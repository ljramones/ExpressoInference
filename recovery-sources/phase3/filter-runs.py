"""A campaign copy without the runs that broke the protocol (display on; 2026-12-13), for re-summarizing.

Copies SRC's environment.json, writes runs.jsonl without the excluded run numbers, and links each kept run's directory
(the summarizers read their CSVs). The excluded runs are listed in DST/excluded.md with the reason.
Usage: filter-runs.py SRC DST N[,N...] "reason"
"""
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
drop = {int(x) for x in sys.argv[3].split(',') if x}
reason = sys.argv[4]
for f in ('environment.json', 'runs.jsonl'):
    if not (src / f).is_file():
        sys.exit(f'MISSING INPUT: {src / f}')
kept, dropped = [], []
for line in open(src / 'runs.jsonl'):
    r = json.loads(line)
    (dropped if r.get('n') in drop else kept).append(r)
# guards fail closed (2026-12-14): a run number that matches nothing is a typo, not an exclusion
unmatched = drop - {r.get('n') for r in dropped}
if unmatched:
    sys.exit(f'no run numbered {sorted(unmatched)} in {src}/runs.jsonl: nothing written')
# a kept measured run without its directory: the summarizers would silently skip its CSVs
lost = [r for r in kept if r.get('dir') and r.get('exit') == 0 and not (src / r['dir']).exists()]
if lost:
    sys.exit(f'MISSING INPUT: {[str(src / r["dir"]) for r in lost]} (kept runs): nothing written')
dst.mkdir(parents=True, exist_ok=False)
shutil.copy(src / 'environment.json', dst / 'environment.json')
with open(dst / 'runs.jsonl', 'w') as out:
    for r in kept:
        out.write(json.dumps(r) + '\n')
        if r.get('dir') and (src / r['dir']).exists():
            (dst / r['dir']).symlink_to((src / r['dir']).resolve())
(dst / 'excluded.md').write_text(f'Excluded from {src}: ' + ', '.join(f"n={r['n']} ({r.get('arm_name')}, {r.get('depth')})" for r in dropped)
                                 + f'.\nReason: {reason}\n')
print(f'kept {len(kept)}, excluded {len(dropped)}: {sorted(drop)}')
