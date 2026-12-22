#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X63 (2026-12-22): the nine UNSW-NB15 designs for 1 million frames per second with the final code (tree x63: the search compares the costs of the index windows). The placed ones of x46 came from the pilot
# script fold_pilot.py, which kept ram_style=distributed from a folding tried before, so their 192-word memories went into LUTs. Two at a time, RTL check by verification_output. Unit x63-real.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd /mnt/data6/finn_plus_work/ablation/x63/placed
echo "start $(date "+%F %T")" >> real.log
one() { while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 14 ]; do sleep 20; done; /mnt/data6/finn_plus_work/paper_builds/run_build.sh "$1" /mnt/data6/finn_plus_work/worktrees/x63; d=$1/output/verification_output; echo "$(basename "$1") $(date +%T) check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
xargs -P 2 -I{} bash -c 'one {}' < real.txt >> real.log 2>&1
echo "done $(date "+%F %T")" >> real.log
