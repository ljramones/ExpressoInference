#!/usr/bin/env bash
set -euo pipefail

# Install the released runtime of ExpressoInference into an isolated Maven repository, verifying each bundle.
repository=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the Maven repository to fill}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

install_bundle() {
    local project=$1 artifact=$2 version=$3 expected=$4
    local archive="$artifact-$version-maven.zip"
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/ljramones/$project/releases/download/v$version/$archive" -o "$scratch/$archive"
    (cd "$scratch" && echo "$expected  $archive" | shasum -a 256 -c -)
    unzip -q "$scratch/$archive" -d "$scratch"
    cp -R "$scratch/$artifact-$version/repository/." "$repository/"
}
mkdir -p "$repository"
install_bundle dynamis-parent dynamis-parent 1.0.1 255cb2855ca4829ac965c10b99d61c046fd1b9b4b0f46ddaaade1c54ed761bff
install_bundle vectrix vectrix 5.0.0 b68f1539d3c6d378c284ad8fdbdb80ebe1d355f149e194656d60b039878902c2
install_bundle DynamisGPU dynamisgpu 2.1.0 19936979a8ec5efbef1b7175d545c3e0a5555b5527296d3f5164f8800e99eed1
# DynamisMLKernels: built from a pinned commit of its main during Phase 2b (install-pinned-kernels.sh); 0.2.1's bundle returns here.
