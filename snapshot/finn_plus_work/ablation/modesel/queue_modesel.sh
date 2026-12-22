#!/bin/bash
# X13 (2026-12-16): UNSW-NB15 1:4 model at 100k, 1M and 5M FPS with the modes restricted to dense, N:M only, DA only (and
# auto at 5M; auto at 100k and 1M are the timing builds hybrid@...). Two builds at a time. Waits for the timing builds.
# usage: systemd-run --user --unit=x13-modesel --collect -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./queue_modesel.sh
B=/mnt/data6/finn_plus_work
busy() { systemctl --user list-units --no-legend --state=active "x3*" "bpwr-*" 2>/dev/null | grep -q .; }
while busy; do sleep 30; done
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd $B/ablation/modesel
export FINN_WORKERS=2
echo "modesel start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/paper-rml < runs.txt >> run.log 2>&1
echo "modesel done $(date "+%F %T")" >> run.log
