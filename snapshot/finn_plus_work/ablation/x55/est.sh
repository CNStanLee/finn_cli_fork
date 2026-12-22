#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X55 (2026-12-22): estimate of the ResNet-18 at 12k FPS with 1:4 in the first three stages and 1:8 or 1:16 in the last one (masks of accuracy/pattern/prune_stage.py, tree x50).
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work
for v in mix8 mix16; do FINN_WORKERS=2 $B/paper_builds/run_build.sh $B/ablation/x55/r18_${v}_12k $B/worktrees/x50; done
