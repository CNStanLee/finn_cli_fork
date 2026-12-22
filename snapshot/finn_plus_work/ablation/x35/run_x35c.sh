#!/bin/bash
# X35 (2026-12-17): estimates of make_x35c.py, two at a time
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
B=/mnt/data6/finn_plus_work; cd $B/ablation/x35; echo "start c $(date "+%F %T")" >> run.log
xargs -P 2 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/x34 < est_c.txt >> run.log 2>&1
echo "done c $(date "+%F %T")" >> run.log
