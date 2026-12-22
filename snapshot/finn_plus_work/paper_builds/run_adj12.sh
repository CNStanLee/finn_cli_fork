#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21 (X51): ResNet-18 with conventional 1:4 weights (groups over adjacent inputs, stride 1), reordered by the compiler, at 12k FPS:
# the placed counterpart of the estimate in ablation/x48.  Same build.yaml as r18_reorder_lr_12k; tree x50, whose build option
# sparse_mvau_lutram_depth (default 64) replaces ablation/x45/fold_pilot.py.  Starts after the dense 12k xclbin and the estimates of X50.
# usage: systemd-run --user --unit=r18-adj12 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; P=$B/paper_builds; cd $P; L=adj12.log
echo "r18_adj_12k waiting $(date "+%F %T")" >> $L
while systemctl --user is-active -q r18-dense12k-u55c || systemctl --user is-active -q x50-est || systemctl --user is-active -q lenet-same-finn; do sleep 60; done
[ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 25 ] || { echo "less than 25 GB on data6 $(date "+%F %T")" >> $L; exit 1; }
echo "r18_adj_12k start $(date "+%F %T"), $(df -BG --output=avail /mnt/data6 | tail -n 1 | tr -d " ") free" >> $L
FINN_WORKERS=3 $B/scratch/memgate.sh 30 $P/run_build.sh $P/r18_adj_12k $B/worktrees/x50 >> $L 2>&1
echo "r18_adj_12k done $(date "+%F %T")" >> $L
