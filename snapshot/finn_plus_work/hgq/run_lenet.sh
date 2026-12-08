#!/bin/bash
# HGQ training of LeNet-5 on MNIST, feature-map formats shared over positions
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py LA --data mnist --epochs 300 --beta-start 1e-8 --beta-end 3e-5 --threads 6 > runs/LA.log 2>&1
echo done
