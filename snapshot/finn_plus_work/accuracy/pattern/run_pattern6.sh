#!/bin/bash
# 2026-12-22: whole channels at half and three quarters of the weights (mask_hessian.py), to compare them with the 1:4 pattern at equal accuracy. After acc-hess, so that only
# one job of mine waits for the GPU at a time; under both GPU locks.
# usage: systemd-run --user --unit=acc-hess6 --collect -q -p MemoryMax=10G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
while systemctl --user is-active -q acc-hess; do sleep 30; done
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python; D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
echo "start 6 $(date "+%F %T")" >> run.log
for s in 0 1 2; do for v in 1of2_layer 3of4_layer 1of2_global; do for try in 1 2 3; do
  flock /mnt/data6/playground/SpLLMFPGA/exp/gpu.lock flock /mnt/data6/playground/rtaudio/_work/locks/gpu.lock $PY -I ../nm_finetune.py $PWD/r18_hess_$v.onnx $D $PWD/r18_hess_${v}_s${s}_ft.onnx --epochs 30 --seed $s > ft_hess_${v}_s$s.log 2>&1; rc=$?
  echo "hess $v seed $s try $try: rc $rc $(tail -1 ft_hess_${v}_s$s.log | cut -c1-90) $(date "+%F %T")" >> run.log; [ $rc = 0 ] && break; sleep 60; done; done; done
echo "done 6 $(date "+%F %T")" >> run.log
