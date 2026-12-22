#!/bin/bash
# X46b (2026-12-21): the two seeds at 5M FPS that x43 had placed with the unit without shallow weight memories in LUTs
# (nm_lane1, nm_lane2), with the recipe of x46. Waits for the estimate sweeps so that the machine is not overbooked. Unit x46b.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x46
while systemctl --user is-active -q x50-depth || systemctl --user is-active -q t-shallow-c; do sleep 20; done
echo "start $(date "+%F %T")" >> real46b.log
printf '%s\n' /mnt/data6/finn_plus_work/ablation/x46/real_nm_lane1@5000000 /mnt/data6/finn_plus_work/ablation/x46/real_nm_lane2@5000000 | \
  xargs -P 2 -I{} /mnt/data6/finn_plus_work/scratch/memgate.sh 15 ../x45/one45.sh {} >> real46b.log 2>&1
echo "done $(date "+%F %T")" >> real46b.log
