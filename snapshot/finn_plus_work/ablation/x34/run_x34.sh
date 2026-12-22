#!/bin/bash
# X34 (2026-12-17): all choices (N:M only, per layer, per run of layers) and their distinct designs through place and route with the RTL check, on tree run/x34-final.
# Replaces the designs of X13 (N:M only), X17, X24 and X25 in the paper, so that every number comes from the same code.
# usage: systemd-run --user --unit=x9-final34 --collect -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
B=/mnt/data6/finn_plus_work; cd $B/ablation/x34; echo "start $(date "+%F %T")" >> run.log
xargs -P 3 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/x34 < est.txt >> run.log 2>&1
echo "estimates done $(date "+%F %T")" >> run.log
python3 distinct.py >> run.log 2>&1 || exit 1
export FINN_WORKERS=2 B
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x34; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
xargs -P 3 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < real.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
