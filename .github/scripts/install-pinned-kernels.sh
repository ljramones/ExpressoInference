#!/usr/bin/env bash
# Phase 2b: builds DynamisMLKernels from the commit in kernels-pin (on its main) and installs it into MAVEN_REPOSITORY
# under its own version (0.2.1-SNAPSHOT), which pom.xml's dynamismlkernels.version must match. Nothing is published.
# The build's shader manifest (SHA-256 over every .metal, .spv and .properties entry of the GPU jar, name and bytes,
# sorted) must equal the Phase 3 qualified build's (DynamisMLKernels 299728c; Phase 3 changes shaders, 2b changed Java only). The pin is dropped when 0.2.1 publishes
# (Phase 3) and its bundle goes into install-bundles.sh; package-release.sh refuses to release while it exists.
set -euo pipefail

repository=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the Maven repository to fill}
here=$(cd "$(dirname "$0")" && pwd)
commit=$(tr -d '[:space:]' < "$here/kernels-pin")
expected_manifest=7214d99f2754767290ae6729e653161c9340b6a945cd88f95c0f9cac338619fb   # the Phase 3 qualified build's kernels
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "kernels-pin must hold a full commit SHA: $commit" >&2; exit 1; }
want=$(python3 -c 'import sys, xml.etree.ElementTree as E; print(E.parse(sys.argv[1]).getroot().find("{*}properties/{*}dynamismlkernels.version").text)' "$here/../../pom.xml")

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git -C "$scratch" init -q
git -C "$scratch" fetch -q --depth 1 https://github.com/ljramones/DynamisMLKernels.git "$commit"
git -C "$scratch" -c advice.detachedHead=false checkout -q FETCH_HEAD
got=$(git -C "$scratch" rev-parse HEAD)
[[ "$got" == "$commit" ]] || { echo "fetched $got, pinned $commit" >&2; exit 1; }
version=$(python3 -c 'import sys, xml.etree.ElementTree as E; print(E.parse(sys.argv[1]).getroot().find("{*}version").text)' "$scratch/pom.xml")
[[ "$version" == "$want" ]] || { echo "DynamisMLKernels $commit is $version; pom.xml wants $want" >&2; exit 1; }

(cd "$scratch" && mvn -B -q -ntp "-Dmaven.repo.local=$repository" -DskipTests install)
jar="$repository/org/dynamisengine/dynamis-ml-kernels-gpu/$version/dynamis-ml-kernels-gpu-$version.jar"
[[ -f "$jar" ]] || { echo "missing $jar" >&2; exit 1; }
manifest=$(python3 - "$jar" <<'PY'
import hashlib, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    entries = sorted((i.filename, hashlib.sha256(z.read(i.filename)).hexdigest()) for i in z.infolist()
                     if not i.is_dir() and not i.filename.startswith('META-INF/') and i.filename.endswith(('.metal', '.spv', '.properties')))
print(hashlib.sha256(''.join(f'{h}  {n}\n' for n, h in entries).encode()).hexdigest())
PY
)
[[ "$manifest" == "$expected_manifest" ]] || { echo "shader change: manifest $manifest, expected the qualified build's $expected_manifest" >&2; exit 1; }
echo "DynamisMLKernels $version built from $commit and installed in $repository; shader manifest = the qualified build's ($manifest)"
