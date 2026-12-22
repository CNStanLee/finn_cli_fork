#!/bin/bash
# X24 (2026-12-16 22:15): the mode selection of X17 and X21 again with the cost of the constant adders of the activations counted (tree run/x24-merge), estimates
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x24; xargs -P 2 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x24 < est.txt >> est.log 2>&1; echo "est done $(date "+%F %T")" >> est.log
