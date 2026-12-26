#!/bin/bash
# Phase 3 qualification: llama.cpp's CLI path (the maintainer, 2026-12-14 13:50 and 17:25: llama.cpp b12977, its CLI path
# with its own prompt-eval and eval timings). Phase 1's oracle build (~/.cache/expresso-oracle, b12977 1579b025, clean
# tree, build-manifest.json) built only llama-bench. This builds llama-completion and llama-tokenize from that same
# source tree with the oracle's own cmake flags into qualification/llama-build (an out-of-source build: the oracle tree
# is only read), then points both binaries and libllama-completion-impl at the ORACLE's libllama, libllama-common and
# libggml* (LC_RPATH = the oracle's bin only; the impl by absolute path), so every GPU kernel and the model code that
# runs is the oracle's, whose hashes build-manifest.json records. campaign.py rechecks the linkage and the hashes.
# Homebrew's llama-completion is the same commit but links Homebrew's separate ggml build, so it is not used.
# CPU only (no GPU work); refuses while a timing window is active. Usage: build-llama.sh
set -u
Q=$(cd "$(dirname "$0")" && pwd)
P=$(dirname "$Q")
O=$HOME/.cache/expresso-oracle/llama.cpp-1579b0254527
B=$Q/llama-build
MK=${QUALIFY_MARKER:-$P/timing-window-active}
[ -e "$MK" ] && { echo "a timing window is active ($MK): no builds"; exit 1; }
python3 - "$O" <<'PY'
import json, subprocess, sys
from pathlib import Path
o = Path(sys.argv[1])
m = json.loads((o / 'build-manifest.json').read_text())
head = subprocess.run(['git', '-C', str(o / 'src'), 'rev-parse', 'HEAD'], capture_output=True, text=True)
st = subprocess.run(['git', '-C', str(o / 'src'), 'status', '--porcelain'], capture_output=True, text=True)
if head.returncode != 0 or st.returncode != 0:
    sys.exit(f'git failed (rev-parse exit {head.returncode}, status exit {st.returncode})')
if head.stdout.strip() != m['commit'] or st.stdout.strip():
    sys.exit(f'oracle source is not {m["commit"]} clean: {head.stdout.strip()}, {len(st.stdout.splitlines())} changed paths')
print(f'oracle source {m["tag"]} {m["commit"][:9]} clean')
PY
rc=$?; [ $rc = 0 ] || exit 1
FLAGS=($(python3 -c "import json;print(' '.join(json.load(open('$O/build-manifest.json'))['cmake']))"))   # no spaces inside a flag
mkdir -p $B
cmake -S $O/src -B $B "${FLAGS[@]}" > $B/cmake.log 2>&1; rc=$?
echo "cmake: exit $rc (${FLAGS[*]})"; [ $rc = 0 ] || { tail -20 $B/cmake.log; exit 1; }
nice -n 15 ninja -C $B -j 6 llama-completion llama-tokenize > $B/ninja.log 2>&1; rc=$?
echo "ninja: exit $rc"; [ $rc = 0 ] || { tail -20 $B/ninja.log; exit 1; }
# the oracle's source tree must still be clean after the build (out-of-source)
st=$(git -C $O/src status --porcelain); rc=$?
[ $rc = 0 ] && [ -z "$st" ] || { echo "the oracle source tree changed during the build: stop"; exit 1; }
python3 - "$O" "$B" <<'PY'
import hashlib, json, re, subprocess, sys
from pathlib import Path
o, b = Path(sys.argv[1]), Path(sys.argv[2])
obin, bbin = o / 'src/build/bin', b / 'bin'
def sh(*c):
    r = subprocess.run(c, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'{" ".join(map(str, c))}: exit {r.returncode}: {r.stderr.strip()[:200]}')
    return r.stdout
def rpaths(f):
    return re.findall(r'cmd LC_RPATH\n\s+cmdsize \d+\n\s+path (.+?) \(offset', sh('otool', '-l', str(f)))
impl = bbin / 'libllama-completion-impl.dylib'
for f in (bbin / 'llama-completion', bbin / 'llama-tokenize', impl):
    for rp in rpaths(f):
        sh('install_name_tool', '-delete_rpath', rp, str(f))
    sh('install_name_tool', '-add_rpath', str(obin), str(f))
    deps = [l.split()[0] for l in sh('otool', '-L', str(f)).splitlines()[1:]]
    if f != impl and '@rpath/libllama-completion-impl.dylib' in deps:
        sh('install_name_tool', '-change', '@rpath/libllama-completion-impl.dylib', str(impl), str(f))
    sh('codesign', '-f', '-s', '-', str(f))
m = json.loads((o / 'build-manifest.json').read_text())
rec = dict(oracle=str(o), commit=m['commit'], tag=m['tag'], cmake=m['cmake'], build=str(b), binaries={}, links={})
for f in (bbin / 'llama-completion', bbin / 'llama-tokenize', impl):
    rec['binaries'][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    deps = [l.split()[0] for l in sh('otool', '-L', str(f)).splitlines()[1:]]
    rec['links'][f.name] = dict(rpaths=rpaths(f), deps=deps)
    for d in deps:
        if d.startswith('@rpath/'):
            name = d.split('/', 1)[1]
            key = f'src/build/bin/{name}'
            if name != f.name and key not in m['binaries']:
                sys.exit(f'{f.name}: dependency {name} is not one of the oracle\'s manifest binaries')
        elif not (d.startswith('/usr/lib/') or d.startswith('/System/') or d == str(impl) or d.startswith('/opt/homebrew/')):
            sys.exit(f'{f.name}: unexpected dependency {d}')
    if rec['links'][f.name]['rpaths'] != [str(obin)]:
        sys.exit(f'{f.name}: rpaths {rec["links"][f.name]["rpaths"]}, not the oracle bin only')
(b / 'qualification-build.json').write_text(json.dumps(rec, indent=1) + '\n')
print('linked to the oracle\'s libraries: ' + ', '.join(f'{k} {v[:12]}' for k, v in rec['binaries'].items()))
PY
rc=$?; [ $rc = 0 ] || exit 1
echo "built: $B/bin/llama-completion, $B/bin/llama-tokenize ($B/qualification-build.json)"
