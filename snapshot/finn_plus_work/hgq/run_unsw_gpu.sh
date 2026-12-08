#!/bin/bash
# more class-balanced UNSW-NB15 trainings on the GPU: two more seeds of the measured setting and a narrower network
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/hgq
export PYTHONPATH=/mnt/data6/finn_plus_work/hgq/site_gpu
python train_hgq2.py UF --data unsw --epochs 1500 --beta-end 1e-3 --threads 2 --balanced --seed 1 > runs/UF.log 2>&1 &
python train_hgq2.py UG --data unsw --epochs 1500 --beta-end 1e-3 --threads 2 --balanced --seed 2 > runs/UG.log 2>&1 &
python train_hgq2.py UH --data unsw --epochs 1500 --beta-end 1e-3 --threads 2 --balanced --hidden 32,32,32 > runs/UH.log 2>&1 &
wait
for r in UF UG UH; do python eval_ckpts.py $r unsw > runs/$r.eval 2>&1; done
echo done
