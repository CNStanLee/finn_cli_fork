#!/bin/bash
# X17 (2026-12-16): mode selection with and without pricing fusion, UNSW-NB15 1:4, 10k to 5M FPS, estimates (tree run/x17-fusion-dse):
# nm = N:M units only, single = layer by layer, segment = runs of layers priced as fused adder graphs
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:$PATH" FINN_WORKERS=1
cd /mnt/data6/finn_plus_work/ablation/x17; xargs -P 4 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x17 < est.txt >> est.log 2>&1
