#!/bin/bash
# X17 (2026-12-16): the designs chosen with fused runs priced, through place and route (as X13), two at a time
# usage: systemd-run --user --unit=x9-segment --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_real.sh
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x17; echo "real start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x17 < runs.txt >> run.log 2>&1; echo "real done $(date "+%F %T")" >> run.log
