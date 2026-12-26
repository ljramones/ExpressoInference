"""The fastest SKINNY variant in SkinnyRowsProbe#variants' table (lowest sum over the cases of its 16-row time), if it is
faster than today's kernel; prints its name or nothing. usage: best_variant.py TABLE"""
import re, sys
from collections import defaultdict
t = defaultdict(float); n = defaultdict(int)
for line in open(sys.argv[1]):
    m = re.match(r'^(?!\(discarded\))\S+\s+\S+\s+\|\s+m\s+16\s+\|\s+(\S+)\s+\|\s+([\d.]+)', line)
    if m: t[m.group(1)] += float(m.group(2)); n[m.group(1)] += 1
full = max(n.values()) if n else 0
cands = {v: s for v, s in t.items() if n[v] == full}
if 'today' in cands:
    best = min(cands, key=cands.get)
    if best != 'today': print(best)
