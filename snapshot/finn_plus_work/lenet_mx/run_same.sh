#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: the mixed LeNet-5 (the model of FlowSparse, 98.52 %) through the default flow of FINN+, without sparse units and adder graphs.
# Same weights, activations and accuracy as full/mx1_*, so every difference comes from the compiler.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
set -u
cd /mnt/data6/finn_plus_work/lenet_mx; T=/mnt/data6/finn_plus_work/worktrees/x42; R=/mnt/data6/finn_plus_work/paper_builds/run_build.sh
mkdir -p full_same; ( set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; python3 make_builds_dense.py exp_mx1_9852 full_same/mxs_ step_out_of_context_synthesis 1000 10000 190000 ) || exit 1
cd full_same
FINN_WORKERS=2 $R $PWD/mxs_190000 $T &
FINN_WORKERS=2 $R $PWD/mxs_10000 $T &
wait
FINN_WORKERS=2 $R $PWD/mxs_1000 $T
echo all done
