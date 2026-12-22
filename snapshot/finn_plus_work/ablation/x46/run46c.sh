#!/bin/bash
# X46c (2026-12-22): the layer-by-layer rule at 5M FPS for the two other seeds with the final unit, to see whether the
# selected design grows for all three seeds when the unit gets better (Table 9 of the paper shows seed 0). Unit x46c.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x46
echo "start $(date "+%F %T")" >> real46c.log
printf '%s\n' /mnt/data6/finn_plus_work/ablation/x46/real_single_lane1@5000000 /mnt/data6/finn_plus_work/ablation/x46/real_single_lane2@5000000 | \
  xargs -P 2 -I{} /mnt/data6/finn_plus_work/scratch/memgate.sh 15 ../x45/one45.sh {} >> real46c.log 2>&1
echo "done $(date "+%F %T")" >> real46c.log
