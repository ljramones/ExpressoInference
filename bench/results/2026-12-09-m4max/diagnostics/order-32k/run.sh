#!/bin/bash
# Does the previous process decide the 32K state? ABBA over pairs, every run cooled (90 s idle) as in the campaign:
# A = a 4K run, then the measured 32K run; B = a 32K run, then the measured 32K run.
O=~/Dynamis/AI-extra/split-work/evidence/27-phase1/order-32k; mkdir -p $O
E=~/Dynamis/AI-extra/ExpressoInference; B=~/.cache/expresso-bench/m2/org/dynamisengine
CP=$E/target/bench-classes:$E/target/expresso-inference-0.1.0-SNAPSHOT.jar:$B/dynamis-gpu-api/2.0.0/dynamis-gpu-api-2.0.0.jar:$B/dynamis-gpu-metal/2.0.0/dynamis-gpu-metal-2.0.0.jar:$B/dynamis-ml-kernels-gpu/0.1.1/dynamis-ml-kernels-gpu-0.1.1.jar:$B/dynamis-gpu-kernels/2.0.0/dynamis-gpu-kernels-2.0.0.jar:$B/dynamis-ml-kernels-cpu/0.1.1/dynamis-ml-kernels-cpu-0.1.1.jar:$B/vectrix-core/5.0.0/vectrix-core-5.0.0.jar
M=~/actions-runner/fixtures/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
n=0
run() {  # depth label
  n=$((n+1)); sleep 90; d=$O/$(printf %02d $n)-$2-$1; mkdir -p $d
  echo "$(date +%H:%M:%S) start $d $(pmset -g batt | head -1 | cut -c15-) powermode=$(pmset -g | awk '/powermode/{print $2}') ci=$(/usr/bin/pgrep -f 'bin/Runner[.]Worker' | wc -l | tr -d ' ')" >> $O/runs.txt
  python3 $E/scripts/with-benchmark-lock.py -- java --enable-native-access=ALL-UNNAMED -Xmx10g -cp "$CP" BenchRun $M $E/bench/fixtures/tokens-32k.csv $1 128 4 2 direct $d > $d/stdout.log 2> $d/stderr.log
  # 2026-12-12: exit status captured before the $(date) substitution, which reset it to 0. The 16 exit=0
  # lines in runs.txt came from that bug; each run's own BENCH_COMPLETE and summary.json confirm it completed.
  rc=$?; echo "$(date +%H:%M:%S) exit=$rc" >> $O/runs.txt
}
for pair in A B B A A B B A; do
  if [ $pair = A ]; then run 4096 A-before; else run 32768 B-before; fi
  run 32768 $pair-measured
done
echo done >> $O/runs.txt
