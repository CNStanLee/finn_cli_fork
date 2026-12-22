#!/bin/bash
# 2026-12-18: ResNet-18 1:4 (weights as trained, stride 12) at 12k FPS, N:M only, with the input reordering of the sparse MVU in the flow:
# tree x41 = x36 (the tree of r18_1of4_12k) + feature/sfcsr-reorder. Same build.yaml and weights as r18_1of4_12k. Waits for the dense 12k build.
# Estimate (ablation/reorder/est_nm_r18@12000): 251380 LUT / 901 RAMB18, against 611968 / 1349 in their order. The mix estimate is the same.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; P=$B/paper_builds; cd $P
echo "r18_reorder_12k waiting $(date "+%F %T")" >> reorder12.log
while systemctl --user is-active -q r18-dense12; do sleep 60; done
echo "r18_reorder_12k start $(date "+%F %T"), $(df -BG --output=avail /mnt/data6 | tail -n 1 | tr -d " ") free" >> reorder12.log
FINN_WORKERS=3 $B/scratch/memgate.sh 30 $P/run_build.sh $P/r18_reorder_12k $B/worktrees/x41 >> reorder12.log 2>&1
echo "r18_reorder_12k done $(date "+%F %T")" >> reorder12.log
