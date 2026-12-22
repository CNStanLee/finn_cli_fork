#!/bin/bash
# 2026-12-22 03:55: the opposite ratio per stage, 1:8 in the first three stages and 1:4 in the last one (few more zero weights, many more zero multiplications); same recipe, under both GPU locks like run_pattern7.sh.
# usage: systemd-run --user --unit=acc-q8 --collect -q -p MemoryMax=10G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file> <variant:seed>...
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python; D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
echo "start 8 $* $(date "+%F %T")" >> run.log
for j in "$@"; do
  v=${j%:*}; s=${j#*:}
  for try in 1 2 3; do
    flock /mnt/data6/playground/SpLLMFPGA/exp/gpu.lock flock /mnt/data6/playground/rtaudio/_work/locks/gpu.lock $PY -I ../nm_finetune.py $PWD/r18_$v.onnx $D $PWD/r18_${v}_s${s}_ft.onnx --epochs 30 --seed $s > ft_${v}_s$s.log 2>&1; rc=$?
    echo "$v seed $s try $try: rc $rc $(tail -1 ft_${v}_s$s.log | cut -c1-60) $(date "+%F %T")" >> run.log; [ $rc = 0 ] && break; sleep 60; done; done
echo "done 8 $* $(date "+%F %T")" >> run.log
