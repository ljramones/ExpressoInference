#!/usr/bin/env bash
# The steps of DynamisGPU@82ad84d .github/workflows/ci.yml, job "vulkan", matrix mode=validation, called with
# gpu_tools_ref=82ad84d (steps with "if: inputs.gpu_tools_ref == ''" are skipped, as on CI).
# Runs as user "runner". The runner's file commands (GITHUB_ENV, GITHUB_PATH) are applied between steps as the
# Actions runner does. Each step runs in GITHUB_WORKSPACE with the shell the runner uses for it.
set -u
# Passed in by container-main.sh; kept as shell variables only, so the steps do not see them.
tools_ref=$GPU_TOOLS_REF
jdk_home=$JDK_HOME
unset GPU_TOOLS_REF JDK_HOME
export HOME=/home/runner
export CI=true GITHUB_ACTIONS=true
export RUNNER_TEMP=/home/runner/work/_temp
export GITHUB_WORKSPACE=/home/runner/work/DynamisMLKernels/DynamisMLKernels
export GITHUB_ENV=$RUNNER_TEMP/_runner_file_commands/set_env
export GITHUB_PATH=$RUNNER_TEMP/_runner_file_commands/add_path
# Job-level env for matrix.mode == validation
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
BASE_PATH=$PATH
OBS=/home/runner/obs
mkdir -p "$OBS"
TIMINGS=$OBS/step-timings.tsv
printf 'step\tstart_epoch\tend_epoch\tseconds\tstatus\n' > "$TIMINGS"
STEP_DIR=$RUNNER_TEMP/steps
mkdir -p "$STEP_DIR"
cd "$GITHUB_WORKSPACE"

apply_file_commands() {
    local line entries=""
    while IFS= read -r line; do
        [[ -z $line ]] && continue
        export "${line%%=*}=${line#*=}"
    done < "$GITHUB_ENV"
    # Each add_path entry goes in front of the earlier ones.
    while IFS= read -r line; do
        [[ -n $line ]] && entries="$line:$entries"
    done < "$GITHUB_PATH"
    export PATH="${entries}${BASE_PATH}"
}

# run_step NAME SHELL_KIND SCRIPT [ENV=VALUE ...]
#   SHELL_KIND "bash"    : shell: bash   -> bash --noprofile --norc -eo pipefail {0}
#   SHELL_KIND "default" : no shell key  -> bash -e {0}
run_step() {
    local name=$1 kind=$2 script=$3 file status start end
    shift 3
    file=$(mktemp "$STEP_DIR/step.XXXXXX.sh")
    printf '%s\n' "$script" > "$file"
    echo "##[group]Run $name"
    printf '%s\n' "$script"
    echo "  env: $*"
    echo "##[endgroup]"
    start=$(date +%s.%N)
    if [[ $kind == bash ]]; then
        env "$@" bash --noprofile --norc -e -o pipefail "$file"
    else
        env "$@" bash -e "$file"
    fi
    status=$?
    end=$(date +%s.%N)
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$start" "$end" "$(python3 -c "print(round($end - $start, 1))")" "$status" >> "$TIMINGS"
    echo "=== step '$name' exit status $status"
    apply_file_commands
    return "$status"
}

fail() {
    echo "=== JOB FAILED at step: $1"
    exit 1
}

# actions/checkout (x2) ran in container-main.sh.

run_step "Set runner tools and validation settings" bash '
tools="$GITHUB_WORKSPACE/scripts"
if [[ -n "$GPU_TOOLS_REF" ]]; then
  tools="$GITHUB_WORKSPACE/.ci/gpu-build-tools/scripts"
  [[ "$(git -C "$tools" rev-parse HEAD)" == "$GPU_TOOLS_REF" ]]
fi
echo "DYNAMISGPU_TOOLS=$tools" >> "$GITHUB_ENV"
echo "VK_LAYER_SETTINGS_PATH=$tools/validation" >> "$GITHUB_ENV"' "GPU_TOOLS_REF=$tools_ref" \
    || fail "Set runner tools and validation settings"

# actions/setup-java@v4 (temurin, 25): the runner's tool cache already holds the JDK; it sets JAVA_HOME and PATH.
echo "##[group]Run actions/setup-java@v4 (distribution temurin, java-version 25, from the tool cache)"
{
    echo "JAVA_HOME=$jdk_home"
    echo "JAVA_HOME_25_ARM64=$jdk_home"
} >> "$GITHUB_ENV"
echo "$jdk_home/bin" >> "$GITHUB_PATH"
apply_file_commands
java -version
setup_java_status=$?
echo "##[endgroup]"
printf 'actions/setup-java (tool cache)\t-\t-\t0\t%s\n' "$setup_java_status" >> "$TIMINGS"
[[ $setup_java_status -eq 0 ]] || fail "setup-java"

run_step "Use a fresh Maven repository for release bundles" bash \
    'bash "$DYNAMISGPU_TOOLS/ci-maven.sh"' \
    || fail "Use a fresh Maven repository for release bundles"

run_step "Install caller release bundles" default \
    'bash .github/scripts/install-bundles.sh' \
    || fail "Install caller release bundles"

run_step "Install lavapipe and the Vulkan loader" default '
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends mesa-vulkan-drivers libvulkan1 vulkan-tools vulkan-validationlayers
ICD=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -1)
echo "VK_DRIVER_FILES=$ICD" >> "$GITHUB_ENV"
echo "VK_LOADER=$(ls /usr/lib/*-linux-gnu/libvulkan.so.1 | head -1)" >> "$GITHUB_ENV"' \
    || fail "Install lavapipe and the Vulkan loader"

run_step "Show the Vulkan device" default \
    "vulkaninfo --summary | grep -E 'deviceName|apiVersion|driverName'" \
    || fail "Show the Vulkan device"

# Observation only: /ci/shim/mvn runs the real mvn unchanged, then keeps a copy of the surefire reports that this
# invocation wrote (gpu-conformance.sh runs mvn three times and the later runs overwrite VulkanAttentionTest's report).
export PATH="/ci/shim:$PATH"
echo "=== environment of the conformance step"
env | sort | grep -E '^(VK_|MAVEN|DYNAMISGPU|JAVA_HOME|PATH|RUNNER_TEMP|GITHUB_WORKSPACE|CI=)'
run_step "Run caller conformance on lavapipe" default \
    'python3 "$DYNAMISGPU_TOOLS/validate-gpu-run.py" bash .github/scripts/gpu-conformance.sh lavapipe "$GPU_MODE"' \
    "GPU_MODE=validation"
conformance_status=$?
echo "=== conformance step exit status $conformance_status"
exit "$conformance_status"
