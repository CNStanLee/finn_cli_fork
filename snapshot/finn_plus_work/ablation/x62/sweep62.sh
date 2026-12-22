#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# X62 (2026-12-22): estimates of ResNet-18 with one ratio everywhere at many targets.  The steps up to the specialised layers do not depend on the target, so they run once per ratio
# (ablation/x55/sweep/pre_<ratio>) and every target starts from there.  usage: sweep62.sh <GB of available memory to wait for> <variant> <target>...
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
B=/mnt/data6/finn_plus_work; X=$B/ablation/x55/sweep; root=$B/worktrees/x50; need=$1; v=$2; shift 2; L=$B/ablation/x62/sweep62_$v.log
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
wait_mem() { while [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -lt "$need" ]; do sleep 10; done; }
P=$X/pre_$v; S=$P/output/intermediate_models/step_specialize_layers.onnx
if [ ! -s "$S" ]; then
	wait_mem; mkdir -p "$P"; sed -e "s/^stop_step: .*/stop_step: step_specialize_layers/" -e "s/^save_intermediate_models: .*/save_intermediate_models: true/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$P/build.yaml"
	cd "$P" && finn build build.yaml $B/accuracy/pattern/r18_lane_$v.onnx --build-path "$P/FINN_TMP" -n 2 --batch > console.log 2>&1; echo "pre $v rc $? $(date '+%F %T')" >> $L; rm -rf "$P/FINN_TMP"
fi
for t in "$@"; do
	D=$X/${v}_$t; [ "$t" = 500 ] && D=$X/check_${v}_$t; [ -s "$D/output/report/estimate_layer_resources.json" ] && continue
	wait_mem; mkdir -p "$D/output/intermediate_models"; ln -sf "$S" "$D/output/intermediate_models/step_specialize_layers.onnx"
	sed -e "s/^target_fps: .*/target_fps: $t/" $B/ablation/x55/r18_mix8_12k/build.yaml > "$D/build.yaml"; echo "start_step: step_target_fps_parallelization" >> "$D/build.yaml"
	cd "$D" && s=$(date +%s) && finn build build.yaml $B/accuracy/pattern/r18_lane_$v.onnx --build-path "$D/FINN_TMP" -n 2 --batch > console.log 2>&1; echo "$v $t rc $? $(($(date +%s) - s)) s $(date '+%F %T')" >> $L; rm -rf "$D/FINN_TMP"
done
echo "done $v $(date '+%F %T')" >> $L
