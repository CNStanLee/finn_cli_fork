#!/bin/bash
# 2026-12-16: does the mode selection ever mix adder graphs and N:M units? UNSW-NB15 1:4 between 1M and 5M FPS and ResNet-18 1:4 (U55C) with the
# adder-graph option on; estimates only (tree run/x9-fused).
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/dse_mid; xargs -P 3 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x9-fused < runs.txt >> run.log 2>&1; echo "done $(date "+%F %T")" >> run.log
