#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# X60 (2026-12-22): where do the zeros of ResNet-18 pay most, over the throughput target?  Estimates with 1:4 everywhere, with 1:8 in the last stage (mix8)
# and with 1:8 in the first three stages (early8); masks of accuracy/pattern/, tree x50, configuration of est.sh; two at a time.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; X=$B/ablation/x55/sweep; mkdir -p $X
one() {
	v=$1; t=$2; D=$X/${v}_$t; [ -s "$D/output/report/estimate_layer_resources.json" ] && exit 0
	mkdir -p "$D"; sed "s/^target_fps: .*/target_fps: $t/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$D/build.yaml"; printf "$B/accuracy/pattern/r18_lane_$v.onnx" > "$D/model_path.txt"
	FINN_WORKERS=2 $B/paper_builds/run_build.sh "$D" $B/worktrees/x50; rm -rf "$D/FINN_TMP"
}
export -f one; export B X
for t in 12000 500 8000 2000 4000 24000; do for v in 1of4 mix8 early8; do echo "$v $t"; done; done | xargs -P 2 -L 1 bash -c 'one "$@"' _ > $B/ablation/x55/est3.log 2>&1
echo "done $(date '+%F %T')" >> $B/ablation/x55/est3.log
