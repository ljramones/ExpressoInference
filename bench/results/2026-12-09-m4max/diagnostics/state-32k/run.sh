#!/bin/bash
# 32K run-to-run state: 8 fresh processes, odd runs after a 90 s idle, even runs back to back; each runs 2 unprofiled
# decode cycles and one profiled cycle, so unprofiled GPU time can be set against the sum of isolated dispatch times.
O=~/Dynamis/AI-extra/split-work/evidence/27-phase1/state-32k; mkdir -p $O
E=~/Dynamis/AI-extra/ExpressoInference; B=~/.cache/expresso-bench/m2/org/dynamisengine
CP=$E/target/bench-classes:$E/target/expresso-inference-0.1.0-SNAPSHOT.jar:$B/dynamis-gpu-api/2.0.0/dynamis-gpu-api-2.0.0.jar:$B/dynamis-gpu-metal/2.0.0/dynamis-gpu-metal-2.0.0.jar:$B/dynamis-ml-kernels-gpu/0.1.1/dynamis-ml-kernels-gpu-0.1.1.jar:$B/dynamis-gpu-kernels/2.0.0/dynamis-gpu-kernels-2.0.0.jar:$B/dynamis-ml-kernels-cpu/0.1.1/dynamis-ml-kernels-cpu-0.1.1.jar:$B/vectrix-core/5.0.0/vectrix-core-5.0.0.jar
M=~/actions-runner/fixtures/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
for i in 1 2 3 4 5 6 7 8; do
  if [ $((i % 2)) = 1 ]; then sleep 90; mode=cooled; else mode=back-to-back; fi
  d=$O/run-$i; mkdir -p $d
  echo "$i $mode $(date +%H:%M:%S) $(pmset -g batt | head -1) powermode=$(pmset -g | awk '/powermode/{print $2}')" >> $O/runs.txt
  python3 $E/scripts/with-benchmark-lock.py -- java --enable-native-access=ALL-UNNAMED -Xmx10g -cp "$CP" BenchRun $M $E/bench/fixtures/tokens-32k.csv 32768 128 2 0 direct $d profile > $d/stdout.log 2> $d/stderr.log
  echo "  exit=$? $(date +%H:%M:%S)" >> $O/runs.txt
done
echo done >> $O/runs.txt
