#!/bin/bash
# LeNet-5 with the cost of the unrolled convolutions weighted 50 times against the folded dense layers
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py LD --data mnist --epochs 240 --beta-start 1e-8 --beta-end 2e-6 --conv-weight 50 --threads 6 > runs/LD.log 2>&1
echo done
