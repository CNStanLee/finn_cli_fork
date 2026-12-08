#!/bin/bash
# long HGQ trainings of LeNet-5 on the GPU (PyTorch for CUDA 12.6 from site_gpu; the project's own build needs a newer driver):
#   LG1  every layer counted once        -> all layers unrolled, no weight memory
#   LG2  convolutions counted 50 times   -> convolutions unrolled, dense layers folded
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
export PYTHONPATH=/mnt/data6/finn_plus_work/hgq/site_gpu
python train_hgq2.py LG1 --data mnist --epochs 1500 --beta-start 3e-8 --beta-end 1e-5 --conv-weight 1 --threads 4 > runs/LG1.log 2>&1 &
python train_hgq2.py LG2 --data mnist --epochs 1500 --beta-start 1e-8 --beta-end 2e-6 --conv-weight 50 --threads 4 > runs/LG2.log 2>&1 &
wait
python eval_ckpts.py LG1 mnist > runs/LG1.eval 2>&1
python eval_ckpts.py LG2 mnist > runs/LG2.eval 2>&1
echo done
