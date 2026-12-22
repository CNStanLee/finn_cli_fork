#!/bin/bash
# X31 (2026-12-17): the 576 x 64 layers of ResNet-18 1:4 alone, and larger ones, as N:M units at foldings of 8k and 12k FPS, with their real weights, new weight memory (x30) and old (x25). The same layers as fused adder graphs
# took 24,226 to 27,411 LUT in r18_hybrid_8k whatever the throughput. Decides whether the mix can pay at 12k FPS.
# usage: systemd-run --user --unit=x9-layer31 --collect -q -p MemoryMax=26G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; X=$B/ablation/x31; set +u; source $B/env.sh > /dev/null 2>&1; cd $X || exit 2
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" X B
one() {  # tree layer PE SIMD
  n=$2_pe$3_simd$4_$1; T=$B/worktrees/$1; export PYTHONPATH=$T/src:$T:$T/finn_xsi LAYER=$2 PE=$3 SIMD=$4 OUT=$X/$n.json; mkdir -p $X/$n
  finn run $X/one_layer.py --build-path $X/$n/tmp -n 1 --skip-dep-update --batch > $X/$n/console.log 2>&1; echo "$n: exit $? $(date "+%F %T")" >> $X/run.log
}
export -f one; echo "start $(date "+%F %T")" >> run.log
xargs -P 2 -L 1 $B/scratch/memgate.sh 10 bash -c 'one "$@"' _ <<R
x30 MVAU_rtl_1 32 36
x30 MVAU_rtl_1 32 24
x30 MVAU_rtl_7 64 36
x30 MVAU_rtl_7 32 24
x30 MVAU_rtl_1 64 24
x30 MVAU_rtl_12 64 12
x30 MVAU_rtl_17 32 18
x30 MVAU_rtl_6 32 12
x30 MVAU_rtl_7 32 12
x25 MVAU_rtl_1 32 24
R
echo "done $(date "+%F %T")" >> run.log
