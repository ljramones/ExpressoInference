"""Compare every entry of a JAR with the same path under a classes directory (byte equality)."""
import sys, zipfile, hashlib
from pathlib import Path
jar, classes = Path(sys.argv[1]), Path(sys.argv[2])
same=diff=missing=0; diffs=[]; miss=[]
with zipfile.ZipFile(jar) as z:
    names=[n for n in z.namelist() if not n.endswith('/') and not n.startswith('META-INF/')]
    for n in names:
        f=classes/n
        if not f.is_file(): missing+=1; miss.append(n); continue
        if z.read(n)==f.read_bytes(): same+=1
        else: diff+=1; diffs.append(n)
extra=[str(p.relative_to(classes)) for p in classes.rglob('*') if p.is_file() and str(p.relative_to(classes)) not in set(names)]
print(f'{jar.name}: identical={same} differing={diff} missing_in_build={missing} extra_in_build={len(extra)}')
for n in diffs[:12]: print('  DIFF', n)
for n in miss[:6]: print('  MISSING', n)
for n in extra[:6]: print('  EXTRA', n)
