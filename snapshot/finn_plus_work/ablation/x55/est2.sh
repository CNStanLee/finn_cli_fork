#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X55 (2026-12-22): as est.sh for 1:8 in the first three stages and 1:4 in the last one.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work
FINN_WORKERS=2 $B/paper_builds/run_build.sh $B/ablation/x55/r18_early8_12k $B/worktrees/x50
