#!/bin/bash
# long HGQ trainings of LeNet-5 (the 240-epoch runs were far from compressed):
#   LE1  every layer counted once        -> all layers unrolled, no weight memory
#   LE2  convolutions counted 50 times   -> convolutions unrolled, dense layers folded
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py LE1 --data mnist --epochs 900 --beta-start 3e-8 --beta-end 1e-5 --conv-weight 1 --threads 6 > runs/LE1.log 2>&1 &
python train_hgq2.py LE2 --data mnist --epochs 900 --beta-start 1e-8 --beta-end 2e-6 --conv-weight 50 --threads 6 > runs/LE2.log 2>&1 &
wait
python eval_ckpts.py LE1 mnist > runs/LE1.eval 2>&1
python eval_ckpts.py LE2 mnist > runs/LE2.eval 2>&1
echo done
