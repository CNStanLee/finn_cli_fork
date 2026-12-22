#!/bin/bash
# X39: two estimates at a time, tree x39
export DSP_IN_LUTS=133 CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x39/x38
echo "start $(date "+%F %T")" >> est.log
xargs -P 2 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x40 < est.txt >> est.log 2>&1
echo "done $(date "+%F %T")" >> est.log
