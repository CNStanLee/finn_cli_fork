#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: mixed LeNet-5 trainings for the two-mode design (train_mx.py): HGQ convolutions counted 50 times as in LG2,
# dense layers 4-bit with a lane 1:4 mask. MX1: dense weights in [-1, 1); MX2: in [-0.5, 0.5). Under the two GPU locks.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
export PYTHONPATH=/mnt/data6/finn_plus_work/hgq/site_gpu
flock /mnt/data6/playground/SpLLMFPGA/exp/gpu.lock flock /mnt/data6/playground/rtaudio/_work/locks/gpu.lock bash -c '
python train_mx.py MX1 --epochs 1500 --dense-int 0 --threads 4 > runs/MX1.log 2>&1 &
python train_mx.py MX2 --epochs 1500 --dense-int -1 --threads 4 > runs/MX2.log 2>&1 &
wait'
python eval_ckpts.py MX1 mnist > runs/MX1.eval 2>&1
python eval_ckpts.py MX2 mnist > runs/MX2.eval 2>&1
echo done
