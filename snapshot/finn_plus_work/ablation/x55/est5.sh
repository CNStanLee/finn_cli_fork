#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# X61 (2026-12-22): does the best place of the zeros move with the throughput target?  Dense first three stages with 1:8 or 1:4 in the last one, next to the distributions of est3.sh / est4.sh.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; X=$B/ablation/x55/sweep
for w in "1118 500" "1114 500" "1118 12000" "2228 2000" "1of4 2000" "mix8 2000" "1118 2000" "1of8 2000"; do
	set -- $w; v=$1; t=$2; D=$X/${v}_$t; [ -s "$D/output/report/estimate_layer_resources.json" ] && continue
	mkdir -p "$D"; sed "s/^target_fps: .*/target_fps: $t/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$D/build.yaml"; printf "$B/accuracy/pattern/r18_lane_$v.onnx" > "$D/model_path.txt"
	FINN_WORKERS=2 $B/paper_builds/run_build.sh "$D" $B/worktrees/x50; rm -rf "$D/FINN_TMP"
done > $B/ablation/x55/est5.log 2>&1
echo "done $(date '+%F %T')" >> $B/ablation/x55/est5.log
