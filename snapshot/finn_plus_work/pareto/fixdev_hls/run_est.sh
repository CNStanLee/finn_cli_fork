#!/bin/bash
# 2026-12-16: estimate-only ResNet-18 dense builds with the default (HLS) matrix unit at high targets, wide folding
# (mvau_wwidth_max 2048), as ../fixdev/w_r18_dense_rtl_* without the RTL specialization. For X6 (device limit, U55C).
B=/mnt/data6/finn_plus_work
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
export FINN_WORKERS=1
cd $B/pareto/fixdev_hls
xargs -P 2 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/paper-run2 < runs.txt > run.log 2>&1
echo "all done" >> run.log
