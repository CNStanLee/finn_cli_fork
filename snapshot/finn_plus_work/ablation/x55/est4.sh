#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# X60 (2026-12-22): the two remaining distributions of zeros at the timed throughput target: 2:4 in the first three stages with 1:8 in the last (2228), 1:8 everywhere.
# Same configuration, tree and masks as est3.sh, one at a time.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; X=$B/ablation/x55/sweep
for w in "2228 12000" "1of8 12000" "2228 500" "1of8 500"; do
	set -- $w; v=$1; t=$2; D=$X/${v}_$t; [ -s "$D/output/report/estimate_layer_resources.json" ] && continue
	mkdir -p "$D"; sed "s/^target_fps: .*/target_fps: $t/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$D/build.yaml"; printf "$B/accuracy/pattern/r18_lane_$v.onnx" > "$D/model_path.txt"
	FINN_WORKERS=2 $B/paper_builds/run_build.sh "$D" $B/worktrees/x50; rm -rf "$D/FINN_TMP"
done > $B/ablation/x55/est4.log 2>&1
echo "done $(date '+%F %T')" >> $B/ablation/x55/est4.log
