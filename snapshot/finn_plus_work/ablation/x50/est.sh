#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X50 (2026-12-21): the 12k ResNet-18 with the build option sparse_mvau_lutram_depth (branch feature/shallow-weight-lutram) instead of
# ablation/x45/fold_pilot.py.  Same model and configuration as ablation/x48, tree worktrees/x50; the foldings and estimates have to be equal.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; cd $B/ablation/x50
for d in r18_lane_12k r18_adj_12k; do FINN_WORKERS=2 $B/paper_builds/run_build.sh $PWD/$d $B/worktrees/x50; done
