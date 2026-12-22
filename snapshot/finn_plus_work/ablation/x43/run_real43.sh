#!/bin/bash
# X43 (2026-12-18): placed designs of real.txt with the RTL check, two at a time through memgate, tree x42 (input reordering)
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
export B=/mnt/data6/finn_plus_work; cd $B/ablation/x43
echo "placed designs start $(date "+%F %T")" >> real.log
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x42; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
xargs -P 2 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < real.txt >> real.log 2>&1
echo "done $(date "+%F %T")" >> real.log
