#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# X61 (2026-12-22): groups that double from stage to stage (1248), and 1:2, 1:2, 1:4, 1:8 (2248), next to the distributions of est3.sh to est5.sh.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; X=$B/ablation/x55/sweep
for w in "1248 500" "1248 12000" "2248 500" "2248 12000"; do
	set -- $w; v=$1; t=$2; D=$X/${v}_$t; [ -s "$D/output/report/estimate_layer_resources.json" ] && continue
	mkdir -p "$D"; sed "s/^target_fps: .*/target_fps: $t/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$D/build.yaml"; printf "$B/accuracy/pattern/r18_lane_$v.onnx" > "$D/model_path.txt"
	FINN_WORKERS=2 $B/paper_builds/run_build.sh "$D" $B/worktrees/x50; rm -rf "$D/FINN_TMP"
done > $B/ablation/x55/est6.log 2>&1
echo "done $(date '+%F %T')" >> $B/ablation/x55/est6.log
