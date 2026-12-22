#!/bin/bash
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x17; xargs -P 4 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x17 < r18.txt >> r18.log 2>&1
