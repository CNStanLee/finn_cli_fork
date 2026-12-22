#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# X62 (2026-12-22): estimates of ResNet-18 with one ratio 1:M everywhere, for the cost of every layer over M (alloc.py); as ablation/x55/est5.sh, tree x50.
# usage: est62.sh <GB of available memory to wait for> <variant:target>...
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; X=$B/ablation/x55/sweep; L=$B/ablation/x62/est62.log; need=$1; shift
for w in "$@"; do
	v=${w%:*}; t=${w#*:}; D=$X/${v}_$t; [ -s "$D/output/report/estimate_layer_resources.json" ] && continue
	while [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -lt "$need" ]; do sleep 10; done
	mkdir -p "$D"; sed "s/^target_fps: .*/target_fps: $t/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$D/build.yaml"; printf "$B/accuracy/pattern/r18_lane_$v.onnx" > "$D/model_path.txt"
	echo "start $v $t $(date '+%F %T')" >> $L
	FINN_WORKERS=2 $B/paper_builds/run_build.sh "$D" $B/worktrees/x50 >> $L 2>&1; rm -rf "$D/FINN_TMP"
done
echo "done $* $(date '+%F %T')" >> $L
