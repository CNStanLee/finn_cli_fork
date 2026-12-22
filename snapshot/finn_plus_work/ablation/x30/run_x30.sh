#!/bin/bash
# X30 (2026-12-17): the choice of the execution forms with the corrected weight memory model (shallow memories are LUTs, their depth is rounded up to a power of two), tree run/x30-memory.
# First the ResNet-18 estimates (they decide the 12k FPS builds), then those of UNSW-NB15 and JSC, then N:M-only designs with shallow memories through place and route with the RTL check.
# usage: systemd-run --user --unit=x9-mem30 --collect -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
B=/mnt/data6/finn_plus_work; cd $B/ablation/x30; echo "start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} $B/scratch/memgate.sh 12 $B/paper_builds/run_build.sh {} $B/worktrees/x30 < r18.txt >> run.log 2>&1
echo "ResNet-18 estimates done $(date "+%F %T")" >> run.log
xargs -P 3 -I{} $B/scratch/memgate.sh 8 $B/paper_builds/run_build.sh {} $B/worktrees/x30 < est.txt >> run.log 2>&1
echo "estimates done $(date "+%F %T")" >> run.log
export FINN_WORKERS=2 B
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x30; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
xargs -P 2 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < real_a.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
