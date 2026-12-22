#!/bin/bash
# X42 (2026-12-18): the 84 estimates of X39 (X34/X35 designs) with tree x42 = x39 + feature/sfcsr-reorder, to see which designs the input reordering changes; then ResNet-18 1:4 at 8k FPS with tree x41
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x42
echo "start $(date "+%F %T")" >> est.log
xargs -P 2 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x42 < est.txt >> est.log 2>&1
FINN_WORKERS=2 /mnt/data6/finn_plus_work/paper_builds/run_build.sh /mnt/data6/finn_plus_work/ablation/reorder/est_nm_r18@8000 /mnt/data6/finn_plus_work/worktrees/x41 >> est.log 2>&1
echo "done $(date "+%F %T")" >> est.log
