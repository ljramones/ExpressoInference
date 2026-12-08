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
install_bundle vectrix vectrix 5.0.0-alpha.2 70b2fe2cc1d1b4d83f90b865f2b1884023fcf4bd42ba8f69a517fea0303cfaca
install_bundle DynamicGPU dynamisgpu 2.0.0-alpha.4 15b4fbac0cb32e8b98f1c69bbef6c797a9d2856b8e627c634c53bf8845420d5f

# DynamisMLKernels has no release yet: build and install it from a pinned commit into the same repository.
kernels_commit=cf25b46920cdfd434fd905e07f61b3976b0954a4
git -c advice.detachedHead=false clone --quiet --filter=blob:none https://github.com/ljramones/DynamisMLKernels.git "$scratch/kernels"
git -C "$scratch/kernels" checkout --quiet "$kernels_commit"
mvn -B -ntp -q -f "$scratch/kernels/pom.xml" "-Dmaven.repo.local=$repository" -DskipTests install
