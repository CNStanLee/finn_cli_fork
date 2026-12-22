#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X50b (2026-12-21): how deep may a weight memory in LUTs be?  ResNet-18 1:4 at 12k FPS, estimates for sparse_mvau_lutram_depth = 0 ... 512.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; cd $B/ablation/x50
while systemctl --user is-active -q x50-est; do sleep 15; done
for n in 128 256 512 0 32 16; do FINN_WORKERS=2 $B/paper_builds/run_build.sh $PWD/depth_$n $B/worktrees/x50; done
