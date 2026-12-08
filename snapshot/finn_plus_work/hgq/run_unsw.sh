#!/bin/bash
# two HGQ trainings of the UNSW-NB15 MLP (593-64-64-64-1), with and without batch norm
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py UA --data unsw --epochs 1500 --beta-end 1e-3 --threads 6 > runs/UA.log 2>&1 &
python train_hgq2.py UB --data unsw --epochs 1500 --beta-end 1e-3 --threads 6 --bn > runs/UB.log 2>&1 &
wait
echo done
