#!/usr/bin/env python3
"""Build the pinned llama.cpp oracle from source, plus this repository's native oracle tools.

The oracle is llama.cpp at the commit in llama-cpp.json, built with Metal. It provides llama-bench for the public
comparison, the reference-logit capture (oracle/reference.cpp) for the accuracy gates, and the tokenizer oracle
(src/test/tokenizer/oracle.cpp). Nothing comes from Homebrew. Output goes to $EXPRESSO_ORACLE_HOME (default
~/.cache/expresso-oracle)/llama.cpp-<commit>; build-manifest.json there records the commit, flags, toolchain and the
SHA-256 of every produced binary. Usage: python3 oracle/build.py [--home DIR] [--print-dir]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PIN = json.loads((HERE / 'llama-cpp.json').read_text())


def home(path=None):
    root = Path(path or os.environ.get('EXPRESSO_ORACLE_HOME') or Path.home() / '.cache/expresso-oracle')
    return root / f"llama.cpp-{PIN['commit'][:12]}"


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(*cmd, cwd=None, capture=False):
    print('+', ' '.join(map(str, cmd)), flush=True)
    if capture:
        return subprocess.check_output(cmd, cwd=cwd, text=True).strip()
    subprocess.run(cmd, cwd=cwd, check=True)


def checkout(src):
    if not (src / '.git').is_dir():
        src.mkdir(parents=True, exist_ok=True)
        run('git', 'init', '-q', cwd=src)
        run('git', 'remote', 'add', 'origin', PIN['repository'], cwd=src)
        run('git', 'fetch', '-q', '--depth', '1', 'origin', PIN['commit'], cwd=src)
        run('git', 'checkout', '-q', '--detach', 'FETCH_HEAD', cwd=src)
    head = run('git', 'rev-parse', 'HEAD', cwd=src, capture=True)
    dirty = run('git', 'status', '--porcelain', '--untracked-files=no', cwd=src, capture=True)
    if head != PIN['commit'] or dirty:
        sys.exit(f'{src} is not a clean checkout of {PIN["commit"]} (HEAD {head})')


def compile_tool(out, sources, includes, libs, build, strict=True):
    # Deprecations stay visible as warnings: this llama.cpp deprecates the llama_batch API it still uses itself.
    # Tools that compile llama.cpp's own sources are built without -Werror (strict=False).
    warnings = ['-Wall', '-Wextra', '-Werror', '-Wno-error=deprecated-declarations'] if strict else []
    cmd = ['clang++', '-std=c++17', '-O2', *warnings, *[f'-I{i}' for i in includes], *map(str, sources)]
    if libs:
        cmd += [f'-L{build / "bin"}', f'-Wl,-rpath,{build / "bin"}', *[f'-l{l}' for l in libs]]
    run(*cmd, '-o', out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--home', help='root directory (default $EXPRESSO_ORACLE_HOME or ~/.cache/expresso-oracle)')
    p.add_argument('--print-dir', action='store_true', help='print the oracle directory and exit')
    a = p.parse_args()
    root = home(a.home)
    if a.print_dir:
        print(root)
        return
    src, build, tools = root / 'src', root / 'src/build', root / 'tools'
    checkout(src)
    run('cmake', '-S', src, '-B', build, *PIN['cmake'])
    run('cmake', '--build', build, '--target', *PIN['targets'])
    tools.mkdir(exist_ok=True)
    inc = [src / 'include', src / 'ggml/include']
    compile_tool(tools / 'reference', [HERE / 'reference.cpp'], inc, ['llama', 'ggml', 'ggml-base'], build)
    compile_tool(tools / 'tokenizer-oracle', [REPO / 'src/test/tokenizer/oracle.cpp'], inc, ['llama', 'ggml', 'ggml-base'], build)
    # The Unicode classifier is internal to libllama; compile its two sources directly.
    compile_tool(tools / 'character-ranges', [REPO / 'src/test/tokenizer/character_ranges.cpp', src / 'src/unicode.cpp',
                                              src / 'src/unicode-data.cpp'], [*inc, src / 'src'], [], build, strict=False)
    binaries = sorted([*build.glob('bin/*.dylib'), build / 'bin/llama-bench', *tools.iterdir()])
    manifest = dict(
        repository=PIN['repository'], tag=PIN['tag'], commit=PIN['commit'], cmake=PIN['cmake'], targets=PIN['targets'],
        compiler=run('clang++', '--version', capture=True).splitlines()[0],
        sdk=run('xcrun', '--show-sdk-version', capture=True), macos=platform.mac_ver()[0], machine=platform.machine(),
        tool_sources={str(s.relative_to(REPO)): sha(s) for s in [HERE / 'reference.cpp', REPO / 'src/test/tokenizer/oracle.cpp',
                                                               REPO / 'src/test/tokenizer/character_ranges.cpp']},
        binaries={str(b.relative_to(root)): sha(b) for b in binaries if b.is_file()})
    (root / 'build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(root)


if __name__ == '__main__':
    main()
