#!/bin/sh
# Build and test ExpressoInference, then stage its artifact as a downloadable Maven repository for a GitHub release
# (target/release). Pass -Dmaven.repo.local=... to build against an isolated repository with the verified bundles.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"
version=$(python3 -c 'import xml.etree.ElementTree as E; print(E.parse("pom.xml").getroot().find("{*}version").text)')
case $version in
  *-SNAPSHOT) echo "pom.xml has snapshot version $version; set the release version first" >&2; exit 1 ;;
esac
# A release never depends on a snapshot or on a DynamisMLKernels commit pin (as during Phase 2a).
# grep: 0 = a snapshot dependency, 1 = none; any other exit is an error and stops the release too (guards fail closed).
snapshot=0
grep -q -- '-SNAPSHOT</' pom.xml || snapshot=$?
if [ -f .github/scripts/kernels-pin ] || [ "$snapshot" -ne 1 ]; then
  [ "$snapshot" -le 1 ] || echo "grep pom.xml failed (exit $snapshot)" >&2
  echo "pom.xml depends on a snapshot (DynamisMLKernels pinned for Phase 2a); release after W6 drops the pin" >&2; exit 1
fi
rm -rf "$repo/target/release"
mvn clean deploy "-DaltDeploymentRepository=github-release::file://$repo/target/release/repository" "$@"
python3 scripts/package-release.py "$version" "$repo/target/release/repository"
