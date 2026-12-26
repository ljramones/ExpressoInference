#!/usr/bin/env python3
"""Hash the shader resources inside a DynamisMLKernels GPU jar, ignoring the Java classes (Larry, 2026-12-12).

2b's DynamisMLKernels changes are Java only, built by the engine's CI at a pinned commit until 0.2.1. The 0.2.0 bundle
hash (47d4c933...) covers the classes too, so it changes with any Java edit. This hashes only the entries a shader change
would touch: every .metal, .spv and .properties entry (name and bytes, sorted by name). The result must equal 0.2.0's
value at every pinned commit; if it differs, a shader change slipped in.

Usage: shader_manifest.py JAR [--expect HEX] [--list]
"""
import argparse
import hashlib
import sys
import zipfile

SHADER_SUFFIXES = ('.metal', '.spv', '.properties')


def manifest(jar):
    entries = []
    with zipfile.ZipFile(jar) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or name.startswith('META-INF/') or not name.endswith(SHADER_SUFFIXES):
                continue
            entries.append((name, hashlib.sha256(z.read(name)).hexdigest()))
    entries.sort()
    digest = hashlib.sha256(''.join(f'{h}  {n}\n' for n, h in entries).encode()).hexdigest()
    return digest, entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jar')
    ap.add_argument('--expect')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    digest, entries = manifest(a.jar)
    counts = {s: sum(1 for n, _ in entries if n.endswith(s)) for s in SHADER_SUFFIXES}
    if a.list:
        for n, h in entries:
            print(h, n)
    print(f'shader manifest {digest} ({len(entries)} entries: '
          + ', '.join(f'{c} {s}' for s, c in counts.items()) + ')')
    if a.expect:
        if digest != a.expect:
            print(f'SHADER CHANGE: expected {a.expect}', file=sys.stderr)
            return 1
        print('shader resources identical to the expected manifest')
    return 0


if __name__ == '__main__':
    sys.exit(main())
