#!/bin/bash
cd /mnt/data6/finn_plus_work/hgq
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
python train_hgq.py A 3000 1e-3 6 > runs/A.log 2>&1 &
python train_hgq.py B 3000 2e-4 6 > runs/B.log 2>&1
wait
echo done > runs/long.done
