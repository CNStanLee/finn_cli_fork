#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22 06:05: as run_pattern8.sh with the corrected masks of nm_finetune.py (every pruned layer keeps its zeros; before, layers with at most half zeros were trained dense, which
# made void ch25_hess_global s0, hess_1of4_global s0 and s1, lane_2228 s0 and lane_1248 s0).  The void results are in void_1222/.
# usage: systemd-run --user --unit=acc-q15 --collect -q -p MemoryMax=10G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file> <variant:seed>...
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python; D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
echo "start 9 $* $(date "+%F %T")" >> run.log
for j in "$@"; do
  v=${j%:*}; s=${j#*:}; [ -s "r18_${v}_s${s}_ft.onnx.json" ] && continue
  for try in 1 2 3; do
    flock /mnt/data6/playground/SpLLMFPGA/exp/gpu.lock flock /mnt/data6/playground/rtaudio/_work/locks/gpu.lock $PY -I ../nm_finetune.py $PWD/r18_$v.onnx $D $PWD/r18_${v}_s${s}_ft.onnx --epochs 30 --seed $s > ft_${v}_s$s.log 2>&1; rc=$?
    echo "$v seed $s try $try: rc $rc $(tail -1 ft_${v}_s$s.log | cut -c1-60) $(date "+%F %T")" >> run.log; [ $rc = 0 ] && break; sleep 60; done; done
echo "done 9 $* $(date "+%F %T")" >> run.log
