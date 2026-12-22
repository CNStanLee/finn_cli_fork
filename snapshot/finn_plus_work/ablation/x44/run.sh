#!/bin/bash
# X44 (2026-12-18): the 84 estimates of X42 (tree x42) and ResNet-18 1:4 at 8k (tree x41) again, with weight memories up to 64 and up to 511
# words counted as LUTRAM (ablation/fold128/fold_probe2.py), to see where the memory style of ram_style "auto" changes the folding search.
# Estimate only. Unit fx-x44, two at a time.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd /mnt/data6/finn_plus_work/ablation/x44
echo "start $(date "+%F %T")" >> run.log
xargs -P 2 -L 1 ./one44.sh < list.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
