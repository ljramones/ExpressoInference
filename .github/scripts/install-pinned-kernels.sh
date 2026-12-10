#!/usr/bin/env bash
# Phase 2a (contract v2): builds DynamisMLKernels from the commit in kernels-pin and installs it into MAVEN_REPOSITORY
# under its own version (0.2.0-SNAPSHOT), which pom.xml's dynamismlkernels.version must match. Nothing is published:
# the snapshot exists only in that local repository. The pin moves as W3-W5 land in DynamisMLKernels and is dropped
# at W6, when the 0.2.0 release bundle goes back into install-bundles.sh.
set -euo pipefail

repository=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the Maven repository to fill}
here=$(cd "$(dirname "$0")" && pwd)
commit=$(tr -d '[:space:]' < "$here/kernels-pin")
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
echo "DynamisMLKernels $version built from $commit and installed in $repository"
