#!/bin/bash
# Phase 3 observability slice, the GPU checks (the maintainer, 2026-12-14 18:20; design note section 18 item 5, and step 3 of
# the order to the Phase 3 gate):
#   1. "bits are unchanged with metrics on"
#        bits-off   the four frozen captures on this build, -Dexpresso.metrics=false (the build's own baseline)
#        bits-on    the four frozen captures, -Dexpresso.metrics=true (the roadmap's gate: byte-identical with metrics on)
#        bits-test  MetricsBitsHardwareTest: off/on/off on one model, both modes (prompt passes, logits steps, admission,
#                   generate() pipelined and not, greedy, biased, stop token, packed questions), growth and refusal, no
#                   device allocation per step with metrics on, receipts (its shader manifest must equal OBS_MANIFEST)
#   2. "overhead is under 0.5% of a 4K decode step"
#        overhead   MetricsOverheadHardwareTest: metrics off and on interleaved ABBA, 12 pairs of 128-token generate()
#                   runs at 4,096 keys, pipelined; overhead = median over pairs of (on / off median inter-token time) - 1
# Machine rules: each part waits until no CI job runs (/usr/bin/pgrep -f 'bin/Runner[.]Worker' finds nothing; a pgrep
# error stops the run) and phase3/timing-window-active is absent; GPU parts hold the benchmark lock (gpu-step.sh, which
# re-checks both under the lock; since the 2026-12-15 rebase, phase3/integration-2026-12-14/gpu-step.sh itself, not
# this directory's copy). The build is CPU only and also waits for both. This script never calls pmset; sleep is
# held off by caffeinate -i -s alone. The overhead part is a timing measurement: run it with the display as the timing
# protocol asks (design note 8d), which this script leaves to the operator.
# Fail closed: every step's exit code goes to OUT/status.txt (captured before anything else runs), and obs-judge.py
# decides from the files; a missing file, an unparsed line or a nonzero exit is a failure. Last line: the judge's verdict.
# Usage: obs-gpu-checks.sh OUT_DIR [PART ...]   (parts: build bits-off bits-on bits-test overhead; default all, in order)
# Env:
#   OBS_MANIFEST  required: the shader manifest digest of the frozen build's DynamisMLKernels jar (shader_manifest.py)
#   OBS_ENGINE    the engine worktree (default scratch/ei-obs, rebased onto the frozen integration head)
#   OBS_M2        the Maven repository with the frozen build's DynamisMLKernels (default scratch/m2-integ). Read only: it
#                 is the tail of OUT_DIR/m2, so nothing is installed or written into it
#   OBS_FLAGS     the frozen arm's JVM flags, added to every run (default none: the winners are defaults by then)
#   OBS_STEP      the GPU step wrapper (default phase3/integration-2026-12-14/gpu-step.sh)
#   OBS_WINDOW    1: run the overhead part inside the lead's declared timing window (2026-12-15). gpu-step.sh and the
#                 waits above never start while phase3/timing-window-active exists, so in this mode: the marker must
#                 exist (and still exist before the part), a CI job is a failure instead of a wait, and the test runs
#                 under the benchmark lock directly (with-benchmark-lock.py, which reuses a lock the window holds).
#                 Only "overhead" may run, and OUT must already hold this engine's build part with every exit 0 (run
#                 "build" into the same OUT before the window); the verdict then covers build and overhead.
set -u
if [ -z "${OBS_CAFFEINATED:-}" ]; then OBS_CAFFEINATED=1 exec /usr/bin/caffeinate -i -s /bin/bash "$0" "$@"; fi
H=$(cd "$(dirname "$0")" && pwd) || exit 1
W=$(cd "$H/../.." && pwd) || exit 1
OUT=${1:?output directory}
shift
PARTS=${*:-build bits-off bits-on bits-test overhead}
E=${OBS_ENGINE:-$W/scratch/ei-obs}
M2=${OBS_M2:-$W/scratch/m2-integ}
MANIFEST=${OBS_MANIFEST:?the frozen build shader manifest digest}
FLAGS=${OBS_FLAGS:-}
FIX=$HOME/actions-runner/fixtures/expresso
GGUF=$HOME/actions-runner/fixtures/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
JUDGE=$H/obs-judge.py
STEP=${OBS_STEP:-$W/phase3/integration-2026-12-14/gpu-step.sh}   # 2026-12-15: the integration's own gpu-step.sh (the lead's rule)
mkdir -p "$OUT" || { echo "VERDICT FAIL: cannot create $OUT"; exit 1; }
OUT=$(cd "$OUT" && pwd)
S=$OUT/summary.txt
ST=$OUT/status.txt
LOCAL=$OUT/m2   # this run's own local repository; OBS_M2 is its read-only tail
log() { echo "$(date +%T) obs: $*" | tee -a "$S"; }
record() { echo "$1 $2 exit $3" >> "$ST"; log "$1 $2: exit $3"; }
for f in "$GGUF" "$JUDGE" "$STEP" "$E/pom.xml" "$E/scripts/checkpoint.py" "$W/tools/shader_manifest.py" \
         "$M2/org/dynamisengine/dynamis-ml-kernels-gpu/0.2.1-SNAPSHOT/dynamis-ml-kernels-gpu-0.2.1-SNAPSHOT.jar"; do
    [ -e "$f" ] || { log "MISSING INPUT: $f"; log "VERDICT FAIL: missing input"; exit 1; }
done
for c in 4k 32k 4k-engine-v2 32k-engine-v2 4k-engine-v2-fast-exact 32k-engine-v2-fast-exact; do
    [ -d "$FIX/$c" ] || { log "MISSING INPUT: $FIX/$c"; log "VERDICT FAIL: missing input"; exit 1; }
done
WINDOW=${OBS_WINDOW:-}
LOCK=$W/scratch/w7-3-arms/v020/src/scripts/with-benchmark-lock.py
GPU=(bash "$STEP")
FINAL_PARTS=$PARTS
if [ -n "$WINDOW" ]; then
    fail_window() { log "window mode: $*"; log "VERDICT FAIL: window mode"; exit 1; }
    [ "$PARTS" = overhead ] || fail_window "runs the overhead part alone, not: $PARTS"
    [ -f "$LOCK" ] || fail_window "MISSING INPUT: $LOCK"
    [ -e "$W/phase3/timing-window-active" ] || fail_window "no declared timing window (phase3/timing-window-active is absent)"
    head=$(git -C "$E" rev-parse HEAD)
    rc=$?
    [ $rc -eq 0 ] || fail_window "git rev-parse failed (exit $rc)"
    dirty=$(git -C "$E" status --porcelain)
    rc=$?
    [ $rc -eq 0 ] && [ -z "$dirty" ] || fail_window "the engine worktree has changes, or git status failed (exit $rc)"
    [ "$(cat "$OUT/engine-head.txt" 2>/dev/null)" = "$head" ] || fail_window "OUT holds no build part of engine $head (run 'build' into this OUT first, outside the window)"
    for step in mvn head classpath manifest; do
        grep -qx "build $step exit 0" "$ST" 2>/dev/null || fail_window "OUT/status.txt lacks 'build $step exit 0'"
    done
    GPU=(python3 "$LOCK" --)
    FINAL_PARTS="build overhead"
fi
log "engine $(git -C "$E" rev-parse --short HEAD) + $(git -C "$E" status --porcelain | wc -l | tr -d ' ') working-tree changes; m2 $M2 (tail); manifest $MANIFEST; flags '${FLAGS:-none}'; parts: $PARTS"

# CPU work waits for the same conditions (no timing window; no CI job). A pgrep error stops the run.
wait_clear() {
    local said=0 s
    if [ -n "$WINDOW" ]; then   # inside the declared window: the marker must stay; a CI job stops the run
        /usr/bin/pgrep -f 'bin/Runner[.]Worker' > /dev/null
        s=$?
        if [ $s -ne 1 ]; then log "window mode: a CI job runs, or pgrep failed (exit $s): stop"; log "VERDICT FAIL: guard"; exit 1; fi
        if [ ! -e "$W/phase3/timing-window-active" ]; then log "window mode: the timing window ended: stop"; log "VERDICT FAIL: guard"; exit 1; fi
        return 0
    fi
    while true; do
        /usr/bin/pgrep -f 'bin/Runner[.]Worker' > /dev/null
        s=$?
        if [ $s -gt 1 ]; then log "pgrep failed (exit $s): stop"; log "VERDICT FAIL: guard"; exit 1; fi
        if [ $s -eq 1 ] && [ ! -e "$W/phase3/timing-window-active" ]; then return 0; fi
        [ $said = 0 ] && log "waiting: CI job or timing window"
        said=1
        sleep 30
    done
}
MVN=(mvn -o -B "-Dmaven.repo.local=$LOCAL" "-Dmaven.repo.local.tail=$M2")

checkpoints() {   # ARM (on|off): the four frozen captures, one locked checkpoint run each
    local arm=$1 value dir mode depth d cap run opts rc
    value=$([ "$arm" = on ] && echo true || echo false)
    dir=$OUT/bits-$arm
    rm -rf "$dir"
    mkdir -p "$dir"
    for mode in default fast-exact; do
        for depth in 4096 32768; do
            d=$([ $depth = 4096 ] && echo 4k || echo 32k)
            run=$dir/$mode-$d
            opts="-Dexpresso.metrics=$value${FLAGS:+ $FLAGS}"
            if [ $mode = default ]; then
                (cd "$E" && JAVA_TOOL_OPTIONS="$opts" bash "$STEP" python3 scripts/checkpoint.py --model "$GGUF" --tokens "$FIX/$d/tokens.csv" \
                    --depth $depth --precision direct --reference "$FIX/$d" --out "$run" --cycles 1 --generation-cycles 1) > "$run.log" 2>&1
                rc=$?
            else
                (cd "$E" && JAVA_TOOL_OPTIONS="-Dexpresso.numeric=fast-exact $opts" bash "$STEP" python3 scripts/checkpoint.py --model "$GGUF" \
                    --tokens "$FIX/$d/tokens.csv" --depth $depth --precision packed --reference "$FIX/$d" --out "$run" --cycles 1 \
                    --generation-cycles 1) > "$run.log" 2>&1
                rc=$?
            fi
            echo $rc > "$run.rc"
            record "bits-$arm" "$mode-$d" $rc
        done
    done
    python3 -I "$JUDGE" bits "$dir" "$arm" "$FLAGS" > "$OUT/bits-$arm-verdict.txt" 2>&1
    rc=$?
    sed 's/^/    /' "$OUT/bits-$arm-verdict.txt" | tee -a "$S"
    record "bits-$arm" judge $rc
}

hardware_test() {   # PART CLASS EXTRA_PROPS...: one test class under the lock, its report kept
    local part=$1 cls=$2 rc
    shift 2
    rm -rf "$E/target/surefire-reports" "$OUT/$part-reports"
    # shellcheck disable=SC2086
    (cd "$E" && "${GPU[@]}" "${MVN[@]}" "-Dnnjava.test.gguf=$GGUF" $FLAGS "$@" "-Dtest=$cls" -Dsurefire.failIfNoSpecifiedTests=false test) \
        > "$OUT/$part.log" 2>&1
    rc=$?
    record "$part" mvn $rc
    mkdir -p "$OUT/$part-reports"
    cp "$E"/target/surefire-reports/TEST-*.xml "$OUT/$part-reports/" 2>/dev/null
    python3 -I "$JUDGE" tests "$OUT/$part-reports" "$cls" > "$OUT/$part-verdict.txt" 2>&1
    rc=$?
    sed 's/^/    /' "$OUT/$part-verdict.txt" | tee -a "$S"
    record "$part" report $rc
}

for part in $PARTS; do
    wait_clear
    case "$part" in
      build)
        (cd "$E" && "${MVN[@]}" -q -DskipTests clean package && "${MVN[@]}" -q \
            org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.outputFile=target/runtime-cp.txt \
            -DincludeScope=runtime) > "$OUT/build.log" 2>&1
        rc=$?
        record build mvn $rc
        git -C "$E" rev-parse HEAD > "$OUT/engine-head.txt"
        rc=$?
        record build head $rc
        cp "$E/target/runtime-cp.txt" "$OUT/runtime-cp.txt" 2>/dev/null
        python3 -I "$JUDGE" classpath "$OUT/runtime-cp.txt" "$M2" > "$OUT/classpath.txt" 2>&1
        rc=$?
        sed 's/^/    /' "$OUT/classpath.txt" | tee -a "$S"
        record build classpath $rc
        python3 -I "$W/tools/shader_manifest.py" "$M2/org/dynamisengine/dynamis-ml-kernels-gpu/0.2.1-SNAPSHOT/dynamis-ml-kernels-gpu-0.2.1-SNAPSHOT.jar" \
            --expect "$MANIFEST" > "$OUT/manifest.log" 2>&1
        rc=$?
        sed 's/^/    /' "$OUT/manifest.log" | tee -a "$S"
        record build manifest $rc ;;
      bits-off) checkpoints off ;;
      bits-on) checkpoints on ;;
      bits-test)
        rm -rf "$OUT/bits-test-out"
        hardware_test bits-test MetricsBitsHardwareTest "-Dexpresso.metricsBits.out=$OUT/bits-test-out"
        python3 -I "$JUDGE" receipts "$OUT/bits-test-out" "$MANIFEST" > "$OUT/receipts-verdict.txt" 2>&1
        rc=$?
        sed 's/^/    /' "$OUT/receipts-verdict.txt" | tee -a "$S"
        record bits-test receipts $rc ;;
      overhead)
        rm -rf "$OUT/overhead"
        hardware_test overhead MetricsOverheadHardwareTest -Dexpresso.metricsOverhead=true "-Dexpresso.metricsOverhead.out=$OUT/overhead"
        python3 -I "$JUDGE" overhead "$OUT/overhead" > "$OUT/overhead-verdict.txt" 2>&1
        rc=$?
        sed 's/^/    /' "$OUT/overhead-verdict.txt" | tee -a "$S"
        record overhead judge $rc ;;
      *) record "$part" unknown-part 1 ;;
    esac
done
# shellcheck disable=SC2086
python3 -I "$JUDGE" final "$OUT" "$FLAGS" "$MANIFEST" "$M2" $FINAL_PARTS > "$OUT/final-verdict.txt" 2>&1
rc=$?
sed 's/^/    /' "$OUT/final-verdict.txt" | tee -a "$S"
if [ $rc -eq 0 ]; then log "VERDICT PASS ($FINAL_PARTS)"; else log "VERDICT FAIL (judge exit $rc; see $OUT/final-verdict.txt)"; exit 1; fi
