#!/bin/bash
# 2026-12-17: places single N:M units of ResNet-18 at 12k FPS with 1:4 aligned to SIMD 36, to check the estimates in this folder. Names as in est_nm_s36@12000/output/report/lane_nm_report.json. Tree x36, read only.
# usage: systemd-run --user --unit=x9-stride36 --collect -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; X=$B/ablation/stride36; cd $X || exit 2
$B/paper_builds/run_build.sh $X/save_nm_s36@12000 $B/worktrees/x36 >> run.log 2>&1
set +u; source $B/env.sh > /dev/null 2>&1
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" X B
one() {  # layer PE SIMD
  n=$1_pe$2_simd$3; T=$B/worktrees/x36; export PYTHONPATH=$T/src:$T:$T/finn_xsi LAYER=$1 PE=$2 SIMD=$3 OUT=$X/$n.json; mkdir -p $X/$n
  finn run $X/one_layer.py --build-path $X/$n/tmp -n 1 --skip-dep-update --batch > $X/$n/console.log 2>&1; echo "$n: exit $? $(date "+%F %T")" >> $X/run.log
}
export -f one
xargs -P 1 -L 1 $B/scratch/memgate.sh 10 bash -c 'one "$@"' _ <<R
MVAU_rtl_1 16 36
MVAU_rtl_7 16 36
MVAU_rtl_12 16 36
MVAU_rtl_17 16 36
R
echo "layers done $(date "+%F %T")" >> run.log
