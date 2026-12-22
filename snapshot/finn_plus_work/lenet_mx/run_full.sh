#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: full builds (to out-of-context place and route) of the mixed LeNet-5 at three targets, two at a time.
# the node simulations need Boost from the conda base environment (as run_reorder_lr12.sh and run_dense8.sh set it)
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd /mnt/data6/finn_plus_work/lenet_mx/full
T=/mnt/data6/finn_plus_work/worktrees/x42
R=/mnt/data6/finn_plus_work/paper_builds/run_build.sh
FINN_WORKERS=2 $R $PWD/mx1_190000 $T &
FINN_WORKERS=2 $R $PWD/mx1_10000 $T &
wait
FINN_WORKERS=2 $R $PWD/mx1_1000 $T
echo all done
