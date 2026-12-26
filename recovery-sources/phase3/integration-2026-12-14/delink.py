"""Make every DynamisMLKernels file in a Maven repository an independent copy, then check that no file in the whole
repository has a link count above 1 (Phase 3 integration, 2026-12-14: Maven install has hard-linked target jars into
repositories, so a later build in the worktree could rewrite the installed jar).

Each file under <repo>/org/dynamisengine/dynamis-ml-kernels-*/ is copied to a temporary name in its directory and renamed
over the original (a new inode, the same bytes, checked by SHA-256). Then every file in the repository is checked:
st_nlink == 1. Also checks that the installed GPU and CPU jars equal the worktree's target jars byte for byte, and
prints their SHA-256. Fails closed: any error, a missing jar, or a link count above 1 is a failure.

Usage: delink.py REPO WORKTREE
"""
import hashlib
import os
import shutil
import sys
from pathlib import Path

VERSION = '0.2.1-SNAPSHOT'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    repo, worktree = Path(sys.argv[1]), Path(sys.argv[2])
    fails = []
    base = repo / 'org/dynamisengine'
    dmk = sorted(p for d in base.glob('dynamis-ml-kernels-*') for p in d.rglob('*') if p.is_file())
    if not dmk:
        fails.append(f'no DynamisMLKernels files under {base}')
    relinked = 0
    for p in dmk:
        before = sha(p)
        n = p.stat().st_nlink
        tmp = p.with_name(p.name + '.delink-tmp')
        shutil.copyfile(p, tmp)
        shutil.copystat(p, tmp)
        os.replace(tmp, p)
        if sha(p) != before:
            fails.append(f'bytes changed while copying {p}')
        if n > 1:
            relinked += 1
    print(f'{len(dmk)} DynamisMLKernels files copied in place ({relinked} had a link count above 1)')
    for module in ('gpu', 'cpu'):
        installed = base / f'dynamis-ml-kernels-{module}/{VERSION}/dynamis-ml-kernels-{module}-{VERSION}.jar'
        target = worktree / f'dynamis-ml-kernels-{module}/target/dynamis-ml-kernels-{module}-{VERSION}.jar'
        if not installed.is_file():
            fails.append(f'MISSING INPUT: {installed}')
            continue
        h = sha(installed)
        print(f'{h}  {installed}')
        if not target.is_file():
            fails.append(f'MISSING INPUT: {target}')
        elif sha(target) != h:
            fails.append(f'installed {module} jar differs from {target}')
        elif target.stat().st_ino == installed.stat().st_ino:
            fails.append(f'installed {module} jar is still the target jar (same inode)')
    linked = [p for p in repo.rglob('*') if p.is_file() and not p.is_symlink() and p.stat().st_nlink > 1]
    links = [p for p in repo.rglob('*') if p.is_symlink()]
    total = sum(1 for p in repo.rglob('*') if p.is_file())
    print(f'{total} files under {repo}: {len(linked)} with a link count above 1, {len(links)} symbolic links')
    for p in linked[:20]:
        fails.append(f'link count {p.stat().st_nlink}: {p}')
    if len(linked) > 20:
        fails.append(f'... and {len(linked) - 20} more with a link count above 1')
    for p in links[:20]:
        fails.append(f'symbolic link: {p}')
    for f in fails:
        print(f'failed: {f}')
    print('DELINK PASS' if not fails else f'DELINK FAIL: {len(fails)}')
    return 0 if not fails else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:   # anything unexpected fails closed
        print(f'failed: delink.py error: {e!r}')
        print('DELINK FAIL: 1')
        sys.exit(1)
