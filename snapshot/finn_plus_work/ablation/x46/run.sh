#!/bin/bash
# X46 (2026-12-18): the 27 designs of make_real46.py, two at a time through ../x45/one45.sh (tree x42, fold_pilot.py). Unit fx-x46.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x46
echo "start $(date "+%F %T")" >> real.log
xargs -P 2 -I{} /mnt/data6/finn_plus_work/scratch/memgate.sh 15 ../x45/one45.sh {} < real.txt >> real.log 2>&1
echo "done $(date "+%F %T")" >> real.log
