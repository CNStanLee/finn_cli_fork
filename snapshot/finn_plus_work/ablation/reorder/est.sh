#!/bin/bash
# 2026-12-18: ResNet-18 1:4 (weights of stride 12, as trained) at 12k FPS with the input reordering in the flow, tree x41 (= x36 + feature/sfcsr-reorder)
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd /mnt/data6/finn_plus_work/ablation/reorder
for d in est_nm_r18 est_mix_r18; do FINN_WORKERS=2 ../../paper_builds/run_build.sh $PWD/$d@12000 /mnt/data6/finn_plus_work/worktrees/x41 >> est.log 2>&1; done
