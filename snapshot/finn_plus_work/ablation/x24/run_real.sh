#!/bin/bash
# X24 (2026-12-16 22:20): the designs of the new mode selection through place and route, with the RTL check: UNSW-NB15 (40 test inputs) with fused runs priced,
# JSC with N:M only / choice per layer / choice per run of layers. Tree run/x24-merge, two at a time. Replaces x17/segment@* and x21/real_*.
# usage: systemd-run --user --unit=x9-real24 --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
B=/mnt/data6/finn_plus_work; cd $B/ablation/x24; echo "real start $(date "+%F %T")" >> run.log
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x24; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one; export B
xargs -P 2 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < runs_real.txt >> run.log 2>&1
echo "real done $(date "+%F %T")" >> run.log
