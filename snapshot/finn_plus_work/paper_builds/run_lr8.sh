#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-22 (X54): ResNet-18 1:4 at 8k FPS with the complete flow (reordering and weights of up to 64 words in LUTs, tree x50), which so far is
# placed only at 12k. Estimate of the matrix units 138,681 LUT / 729 RAMB18 against 118,102 / 918 without the shallow weights in LUTs
# (placed 172,005 / 1,042 for the whole design). Same build.yaml as r18_reorder_8k. Starts after r18-adj12.
# usage: systemd-run --user --unit=r18-lr8 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; P=$B/paper_builds; cd $P; L=lr8.log
echo "r18_reorder_lr_8k waiting $(date "+%F %T")" >> $L
while systemctl --user is-active -q r18-dense12k-u55c || systemctl --user is-active -q r18-adj12; do sleep 60; done
[ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 20 ] || { echo "less than 20 GB on data6 $(date "+%F %T")" >> $L; exit 1; }
echo "r18_reorder_lr_8k start $(date "+%F %T"), $(df -BG --output=avail /mnt/data6 | tail -n 1 | tr -d " ") free" >> $L
FINN_WORKERS=3 $B/scratch/memgate.sh 30 $P/run_build.sh $P/r18_reorder_lr_8k $B/worktrees/x50 >> $L 2>&1
echo "r18_reorder_lr_8k done $(date "+%F %T")" >> $L
