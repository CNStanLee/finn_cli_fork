#!/bin/bash
# X21 (2026-12-16): is the mixed choice also better on a second network? JSC (3 nets), 200k to 50M FPS, estimates, tree run/x18-fuse-bias (bias in the fused run)
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x21; xargs -P 3 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x18 < est.txt >> est.log 2>&1; echo "est done $(date "+%F %T")" >> est.log
