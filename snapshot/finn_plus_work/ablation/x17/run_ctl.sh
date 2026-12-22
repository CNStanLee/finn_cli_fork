#!/bin/bash
# X17 controls (2026-12-16 20:20): N:M only and the choice per layer (no fused runs priced) at 500k and 2M FPS, through place and route, two at a time,
# same tree as the segment@* runs of run_real.sh
# usage: systemd-run --user --unit=x9-ctl --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x17; echo "ctl start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/x17 < runs_ctl.txt >> run.log 2>&1; echo "ctl done $(date "+%F %T")" >> run.log
