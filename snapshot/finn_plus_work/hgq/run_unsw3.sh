#!/bin/bash
# class-balanced HGQ trainings of the UNSW-NB15 MLP with the regularisers of FINN's recipe
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py UD --data unsw --epochs 1000 --beta-end 1e-3 --threads 4 --balanced --bn --dropout 0.5 > runs/UD.log 2>&1 &
python train_hgq2.py UE --data unsw --epochs 1000 --beta-end 1e-3 --threads 4 --balanced --dropout 0.3 > runs/UE.log 2>&1 &
wait
echo done
