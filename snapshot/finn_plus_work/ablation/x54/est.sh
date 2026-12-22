#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X54 (2026-12-22): the ResNet-18 at 8k FPS with the complete flow (reordering and shallow weights in LUTs, tree x50), which Table 12 only shows at 12k.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; FINN_WORKERS=2 $B/paper_builds/run_build.sh $B/ablation/x54/r18_lane_8k $B/worktrees/x50
