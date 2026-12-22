#!/bin/bash
# 2026-12-22 02:40: replaces the rest of run_pattern5.sh (seeds 1 and 2) and run_pattern6.sh, in the order of their use for the paper: a ratio per stage (prune_stage.py),
# the second-order channel baselines, and whole channels at half and three quarters of the weights.  Same recipe and seeds as the other patterns; one job at a time, under both GPU locks.
# usage: systemd-run --user --unit=acc-q7 --collect -q -p MemoryMax=10G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python; D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
echo "start 7 $(date "+%F %T")" >> run.log
for j in lane_mix8:0 hess_1of4_global:1 hess_1of2_global:0 hess_1of4_global:2 hess_1of4_layer:1 lane_mix8:1 lane_mix8:2 hess_1of4_layer:2 hess_3of4_layer:0 hess_1of2_layer:0 lane_mix16:0 hess_1of2_global:1 hess_1of2_global:2; do
  v=${j%:*}; s=${j#*:}; [ -s skip7.txt ] && grep -qx "$j" skip7.txt && { echo "$j skipped" >> run.log; continue; }
  for try in 1 2 3; do
    flock /mnt/data6/playground/SpLLMFPGA/exp/gpu.lock flock /mnt/data6/playground/rtaudio/_work/locks/gpu.lock $PY -I ../nm_finetune.py $PWD/r18_$v.onnx $D $PWD/r18_${v}_s${s}_ft.onnx --epochs 30 --seed $s > ft_${v}_s$s.log 2>&1; rc=$?
    echo "$v seed $s try $try: rc $rc $(tail -1 ft_${v}_s$s.log | cut -c1-60) $(date "+%F %T")" >> run.log; [ $rc = 0 ] && break; sleep 60; done; done
echo "done 7 $(date "+%F %T")" >> run.log
