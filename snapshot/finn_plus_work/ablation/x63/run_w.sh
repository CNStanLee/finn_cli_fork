#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X63w (2026-12-22): the same 45 estimates with tree x63, where the folding search compares the costs of the index windows instead of taking the one with the fewest bits
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x63/window
echo "start $(date "+%F %T")" >> est.log
xargs -P 4 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x63 < est.txt >> est.log 2>&1
echo "done $(date "+%F %T")" >> est.log
