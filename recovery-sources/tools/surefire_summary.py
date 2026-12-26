"""Summarize per-module surefire totals from a Maven log: module, run, failures, errors, skipped."""
import re, sys
mod=None; rows=[]; pending=False
for line in open(sys.argv[1], errors='replace'):
    m=re.search(r'Building (.+?) [0-9][^ ]* +\[', line) or re.search(r'--< [^:]+:([^ ]+) >--', line)
    if m: mod=m.group(1).strip()
    if 'Results:' in line: pending=True; continue
    t=re.search(r'Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)$', line.strip())
    if pending and t:
        rows.append((mod,*map(int,t.groups()))); pending=False
tot=[sum(r[i] for r in rows) for i in range(1,5)]
for r in rows: print(f'{r[0]:<40} run={r[1]:>4} fail={r[2]} err={r[3]} skip={r[4]}')
print(f'{"TOTAL":<40} run={tot[0]:>4} fail={tot[1]} err={tot[2]} skip={tot[3]}')
