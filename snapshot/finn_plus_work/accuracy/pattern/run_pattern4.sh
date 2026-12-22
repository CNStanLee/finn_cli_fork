#!/bin/bash
# 2026-12-21: structured baseline (whole input channels, 1/4 kept per layer) with the recipe of the other patterns, three seeds; under both GPU locks.
# usage: systemd-run --user --unit=acc-chan --collect -q -p MemoryMax=10G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python; D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
echo "start 4 $(date "+%F %T")" >> run.log
for s in 0 1 2; do for try in 1 2 3; do
  flock /mnt/data6/playground/SpLLMFPGA/exp/gpu.lock flock /mnt/data6/playground/rtaudio/_work/locks/gpu.lock $PY -I ../nm_finetune.py $PWD/r18_chan_1of4.onnx $D $PWD/r18_chan_1of4_s${s}_ft.onnx --epochs 30 --seed $s > ft_chan_s$s.log 2>&1; rc=$?
  echo "chan seed $s try $try: rc $rc $(tail -1 ft_chan_s$s.log | cut -c1-90) $(date "+%F %T")" >> run.log; [ $rc = 0 ] && break; sleep 60; done; done
echo "done $(date "+%F %T")" >> run.log
