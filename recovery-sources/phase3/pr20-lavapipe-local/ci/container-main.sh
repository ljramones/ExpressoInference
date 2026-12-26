#!/usr/bin/env bash
# Runs as root inside ubuntu:26.04 (the image of CI's ubuntu-latest runner on 2026-12-14).
# Phase 1 stands in for the hosted runner image, the two actions/checkout steps and actions/setup-java.
# Phase 2 runs the job's own steps, in order, as the unprivileged user "runner" (ci-steps.sh).
set -uo pipefail
export LANG=C.UTF-8
echo "=== container start $(date -u +%FT%TZ) arch=$(uname -m) nproc=$(nproc)"
head -4 /etc/os-release

DMK_SHA=f70f44e2ff75529698c95e7dc75206ce14df263d
GPU_TOOLS_REF=82ad84d9b7f9204cfb558b648fd1410e9362a166
JDK_URL=https://github.com/adoptium/temurin25-binaries/releases/download/jdk-25.0.5.1%2B2/OpenJDK25U-jdk_aarch64_linux_hotspot_25.0.5.1_2.tar.gz
JDK_SHA256=c37879e0d08eeb1baa69fcbb7758cd455b7b1c0ceab1e2a136ccb1713c530984
JDK_HOME=/opt/hostedtoolcache/Java_Temurin-Hotspot_jdk/25.0.5-2/arm64

prep() {
    set -e
    export DEBIAN_FRONTEND=noninteractive
    # Tools the hosted runner image already has. The apt lists are removed after, so the job's own
    # "apt-get update" starts from nothing, as on a fresh runner.
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends ca-certificates curl python3 unzip perl git sudo >/dev/null
    rm -rf /var/lib/apt/lists/*
    useradd -m -s /bin/bash runner
    echo 'runner ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/runner
    chmod 0440 /etc/sudoers.d/runner
    # actions/setup-java resolves Temurin 25.0.5+2 from the runner's tool cache: the same build, for aarch64.
    curl -fsSL --retry 3 -o /tmp/jdk.tar.gz "$JDK_URL"
    echo "$JDK_SHA256  /tmp/jdk.tar.gz" | sha256sum -c -
    mkdir -p "$JDK_HOME"
    tar -xzf /tmp/jdk.tar.gz -C "$JDK_HOME" --strip-components=1
    rm /tmp/jdk.tar.gz
    # actions/checkout: the PR head (its tree equals CI's merge commit 13e41ad, because main 1c6fa85 is an ancestor),
    # then the reusable tools at GPU_TOOLS_REF with sparse-checkout "scripts".
    runuser -u runner -- bash -euo pipefail -c "
        git config --global advice.detachedHead false
        git config --global --add safe.directory '*'
        mkdir -p /home/runner/work/_temp/_runner_file_commands /home/runner/work/DynamisMLKernels
        cd /home/runner/work/DynamisMLKernels
        git clone -q --no-checkout /inputs/dmk.git DynamisMLKernels
        cd DynamisMLKernels
        git checkout -q --detach $DMK_SHA
        git log -1 --format='checked out %H tree %T'
        git clone -q --no-checkout /inputs/gpu-tools.git .ci/gpu-build-tools
        git -C .ci/gpu-build-tools sparse-checkout set scripts
        git -C .ci/gpu-build-tools checkout -q --detach $GPU_TOOLS_REF
        git -C .ci/gpu-build-tools log -1 --format='tools at %H'
        touch /home/runner/work/_temp/_runner_file_commands/set_env /home/runner/work/_temp/_runner_file_commands/add_path
    "
}

prep_start=$(date +%s)
(prep)
prep_status=$?
prep_end=$(date +%s)
echo "=== prep status $prep_status in $((prep_end - prep_start)) s"
if [[ $prep_status -ne 0 ]]; then
    echo "PREP FAILED"
    exit 90
fi

# Phase 2: the job's steps, with a clean environment like a runner step's.
runuser -u runner -- env -i HOME=/home/runner USER=runner LANG=C.UTF-8 \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    JDK_HOME="$JDK_HOME" GPU_TOOLS_REF="$GPU_TOOLS_REF" \
    bash /ci/ci-steps.sh </dev/null
steps_status=$?
echo "=== job steps status $steps_status"

# Copy the results to the host-mounted /out (observation only, after the job).
mkdir -p /out/surefire
ws=/home/runner/work/DynamisMLKernels/DynamisMLKernels
for module in dynamis-ml-kernels-cpu dynamis-ml-kernels-gpu; do
    if [[ -d $ws/$module/target/surefire-reports ]]; then
        cp -R "$ws/$module/target/surefire-reports" "/out/surefire/$module"
    fi
done
[[ -d /home/runner/obs ]] && cp -R /home/runner/obs/. /out/
dpkg-query -W mesa-vulkan-drivers libvulkan1 vulkan-tools vulkan-validationlayers > /out/package-versions.txt 2>&1
"$JDK_HOME/bin/java" -version > /out/java-version.txt 2>&1
chmod -R a+rX /out
exit "$steps_status"
