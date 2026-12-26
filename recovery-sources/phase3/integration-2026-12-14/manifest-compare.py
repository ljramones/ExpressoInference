"""Compare the integrated GPU jar's shader manifest with its source branches' (Phase 3 integration, 2026-12-14).

The shader manifest (tools/shader_manifest.py) is every .metal, .spv and .properties entry of the GPU jar, name and
bytes. A branch's entries are derived from its git tree (dynamis-ml-kernels-gpu/src/main/resources/, the files the jar
packs). The method is checked first: each source given with --expect COMMIT=DIGEST must give that digest (the digest of
that branch's built jar, from its agent's evidence). Then the integrated jar must hold:
  - exactly the union of the sources' entry names;
  - every .metal and .spv entry byte-identical to every source that has it (pre-existing and new kernels alike);
  - each .properties entry holding every key of every source, with the source's value (where the sources agree), except
    the generated source.sha256 (the hash of the merged slang sources, which must differ).
Fails closed: any error, a source digest mismatch, or any difference is a failure.

Usage: manifest-compare.py --repo DMK_WORKTREE --jar JAR --source COMMIT [--source COMMIT ...] [--expect COMMIT=DIGEST ...]
"""
import argparse
import hashlib
import subprocess
import sys
import zipfile

PREFIX = 'dynamis-ml-kernels-gpu/src/main/resources/'
SUFFIXES = ('.metal', '.spv', '.properties')


def digest(entries):
    return hashlib.sha256(''.join(f'{h}  {n}\n' for n, h in sorted(entries.items())).encode()).hexdigest()


def git_entries(repo, commit):
    names = subprocess.run(['git', '-C', repo, 'ls-tree', '-r', '--name-only', commit, PREFIX], capture_output=True, text=True,
                           check=True).stdout.split('\n')
    out = {}
    for n in names:
        if n.endswith(SUFFIXES):
            data = subprocess.run(['git', '-C', repo, 'show', f'{commit}:{n}'], capture_output=True, check=True).stdout
            out[n[len(PREFIX):]] = data
    return out


def jar_entries(jar):
    out = {}
    with zipfile.ZipFile(jar) as z:
        for info in z.infolist():
            n = info.filename
            if info.is_dir() or n.startswith('META-INF/') or not n.endswith(SUFFIXES):
                continue
            out[n] = z.read(n)
    return out


def props(data):
    return dict(l.split('=', 1) for l in data.decode().splitlines() if '=' in l and not l.lstrip().startswith('#'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--jar', required=True)
    ap.add_argument('--source', action='append', required=True)
    ap.add_argument('--expect', action='append', default=[])
    a = ap.parse_args()
    fails = []
    sha = lambda b: hashlib.sha256(b).hexdigest()
    src = {c: git_entries(a.repo, c) for c in a.source}
    for c, e in src.items():
        print(f'source {c}: shader manifest {digest({n: sha(b) for n, b in e.items()})} ({len(e)} entries)')
    for x in a.expect:
        c, want = x.split('=', 1)
        got = digest({n: sha(b) for n, b in (src[c] if c in src else git_entries(a.repo, c)).items()})
        ok = got == want
        print(f'method check {c}: git-tree manifest {got} {"=" if ok else "!="} its built jar\'s {want}')
        if not ok:
            fails.append(f'method check failed for {c}')
    mine = jar_entries(a.jar)
    print(f'integrated jar {a.jar}: shader manifest {digest({n: sha(b) for n, b in mine.items()})} ({len(mine)} entries: '
          + ', '.join(f'{sum(1 for n in mine if n.endswith(s))} {s}' for s in SUFFIXES) + ')')
    union = set().union(*(e.keys() for e in src.values()))
    for n in sorted(union - mine.keys()):
        fails.append(f'missing from the integrated jar: {n}')
    for n in sorted(mine.keys() - union):
        fails.append(f'not in any source: {n}')
    kernels = same = 0
    for n in sorted(union & mine.keys()):
        have = {c: e[n] for c, e in src.items() if n in e}
        if n.endswith('.properties'):
            mp = props(mine[n])
            keys = set().union(*(props(b).keys() for b in have.values()))
            for k in sorted(keys):
                vals = {props(b)[k] for b in have.values() if k in props(b)}
                if k not in mp:
                    fails.append(f'{n}: key {k} missing')
                elif k == 'source.sha256':
                    continue
                elif len(vals) > 1:
                    fails.append(f'{n}: sources disagree on {k}: {sorted(vals)[:3]}')
                elif mp[k] not in vals:
                    fails.append(f'{n}: {k} differs from the sources')
            extra = sorted(set(mp) - keys)
            print(f'{n}: {len(mp)} keys; the sources\' union {len(keys)} keys, every one present with its value '
                  f'(source.sha256 excepted); {len(extra)} keys in no source {extra[:5]}')
            if extra:
                fails.append(f'{n}: keys in no source: {extra[:5]}')
            continue
        kernels += 1
        if len(set(have.values())) > 1:
            fails.append(f'sources disagree on {n}: {sorted(have)}')
        if all(b == mine[n] for b in have.values()):
            same += 1
        else:
            fails.append(f'{n} differs from ' + ', '.join(c for c, b in have.items() if b != mine[n]))
    print(f'.metal/.spv entries: {kernels} in the integrated jar, {same} byte-identical to every source that has them')
    by = {c: len(set(e) - set().union(*(o.keys() for d, o in src.items() if d != c))) for c, e in src.items()}
    print('entries only one source has: ' + ', '.join(f'{c} {k}' for c, k in by.items()))
    for f in fails:
        print(f'failed: {f}')
    print('MANIFEST PASS' if not fails else f'MANIFEST FAIL: {len(fails)}')
    return 0 if not fails else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print(f'failed: manifest-compare.py error: {e!r}')
        print('MANIFEST FAIL: 1')
        sys.exit(1)
