#!/bin/bash
# 2026-12-18: ResNet-18 1:4 (weights as trained, stride 12) at 8k FPS, N:M only, with the input reordering (tree x41); same build.yaml and weights
# as r18_1of4_8k. Estimate (ablation/reorder/est_nm_r18@8000): 135839 LUT / 995 RAMB18, against 300880 / 1177 in their order. Waits for r18-reorder12.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; P=$B/paper_builds; cd $P
echo "r18_reorder_8k waiting $(date "+%F %T")" >> reorder8.log
while systemctl --user is-active -q r18-reorder12; do sleep 60; done
echo "r18_reorder_8k start $(date "+%F %T"), $(df -BG --output=avail /mnt/data6 | tail -n 1 | tr -d " ") free" >> reorder8.log
FINN_WORKERS=3 $B/scratch/memgate.sh 30 $P/run_build.sh $P/r18_reorder_8k $B/worktrees/x41 >> reorder8.log 2>&1
echo "r18_reorder_8k done $(date "+%F %T")" >> reorder8.log
