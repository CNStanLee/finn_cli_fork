#!/bin/bash
# X45 (2026-12-18): pilot of the memory-style change: X43's nm_lane1@2M and nm_UNSW_1of4@2M placed again with the weight memories of up to
# 64 words in LUTRAM (fold_pilot.py, tree x42 unchanged). X44 estimates: 3,927 / 3,991 eq against 8,535 / 8,599 (placed X43: 8,080 / 8,113).
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x45
echo "start $(date "+%F %T")" >> real.log
xargs -P 2 -I{} /mnt/data6/finn_plus_work/scratch/memgate.sh 15 ./one45.sh {} < real.txt >> real.log 2>&1
echo "done $(date "+%F %T")" >> real.log
