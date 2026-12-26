#!/bin/bash
# Every one-row SKINNY pipeline (QROWS = 1): 4 kernels x 6 formats x QTPC 16/32 x default/fast exact, compiled from the
# pre-port (6cda209) and fixed (aa66d0d) sources; compares the GPU slice section by section (the compiler's timing
# statistics, __GPU_STATS_MD, and the embedded AIR, __metallib, excluded: the AIR source differs by design).
cd "$(dirname "$0")"; mkdir -p out; n=0; same=0; diff=0; fail=0
for k in gemm_q_skinny gemm_q_skinny_h gemm_q_skinny_bf16 gemm_q_skinny_bf16_h; do
 for fb in 0:32 1:32 2:32 3:256 4:256 5:256; do f=${fb%:*}; b=${fb#*:}
  for tpc in 16 32; do for rm in "" "8=1"; do
   tag=$k-f$f-t$tpc$([ -n "$rm" ] && echo -fx); n=$((n+1)); ok=1
   for r in 6cda209 aa66d0d; do
     ./archive $r/$k.metal $k out/$tag-$r.metallib 1=$f 2=$b 3=1 4=$tpc $rm > out/$tag-$r.log 2>&1 \
       && xcrun metal-lipo out/$tag-$r.metallib -thin applegpu_g16s -output out/$tag-$r.gpu \
       && python3 sections.py out/$tag-$r.gpu __compute out/$tag-$r.compute > /dev/null \
       && python3 sections.py out/$tag-$r.compute | grep -v __GPU_STATS_MD > out/$tag-$r.sections \
       && python3 sections.py out/$tag-$r.gpu | grep -v "__metallib\|,__compute " >> out/$tag-$r.sections || ok=0
   done
   if [ $ok = 0 ]; then fail=$((fail+1)); echo "$tag: compile failed ($(tail -1 out/$tag-*.log | tr '\n' ' ' | cut -c1-160))"
   elif cmp -s out/$tag-6cda209.sections out/$tag-aa66d0d.sections; then same=$((same+1)); echo "$tag: identical ($(grep __text out/$tag-aa66d0d.sections | cut -d' ' -f2))"
   else diff=$((diff+1)); echo "$tag: DIFFERENT"; diff out/$tag-6cda209.sections out/$tag-aa66d0d.sections; fi
  done; done
 done
done
echo "pipelines $n: identical $same, different $diff, failed $fail"
