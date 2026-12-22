#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X48 (2026-12-21): the ResNet-18 trained with the conventional 1:4 pattern (groups of four neighbouring inputs, stride 1) through the same flow as
# the final 12k design: the input reordering turns it into a lane-aligned one, so both should get the same foldings.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; cd $B/ablation/x48
for d in r18_adj_12k r18_lane_12k r18_adj_8k; do FINN_WORKERS=2 $B/paper_builds/run_build_lr.sh $PWD/$d $B/worktrees/x41 >> est.log 2>&1; done
