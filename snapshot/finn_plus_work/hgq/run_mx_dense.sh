#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: dense 4-bit LeNet-5 as the baseline of the mixed one (train_mx_dense.py), on the CPU because the GPU is taken.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_mx_dense.py MXD --epochs 240 --dense-net --threads 5 > runs/MXD.log 2>&1
python eval_ckpts.py MXD mnist > runs/MXD.eval 2>&1
echo done
