#!/bin/bash
# HGQ training of the UNSW-NB15 MLP with class-balanced loss
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py UC --data unsw --epochs 1500 --beta-end 1e-3 --threads 6 --balanced > runs/UC.log 2>&1
echo done
