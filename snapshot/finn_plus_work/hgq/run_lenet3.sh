#!/bin/bash
# LeNet-5 again with a gentler cost pressure: the first run lost accuracy too early
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
python train_hgq2.py LC --data mnist --epochs 240 --beta-start 3e-8 --beta-end 5e-6 --threads 6 > runs/LC.log 2>&1
echo done
