#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X63 (2026-12-22): the UNSW-NB15 designs of Fig. 18(a) and Table 8 estimated again with the final code (tree x50), to see which of the placed ones it would not choose any more
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x63
echo "start $(date "+%F %T")" >> est.log
xargs -P 4 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x50 < est.txt >> est.log 2>&1
echo "done $(date "+%F %T")" >> est.log
