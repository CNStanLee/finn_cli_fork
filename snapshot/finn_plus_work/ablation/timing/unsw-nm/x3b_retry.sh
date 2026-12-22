#!/bin/bash
# 2026-12-16: the three timing builds of x3_night.sh again. They failed after 8 to 11 minutes in "cmake" of the node
# simulations (Could NOT find Boost): a systemd service does not have the conda paths of the interactive shell, from which
# the earlier timing builds were started and through which cmake finds the Boost of ~/anaconda3. Same paths set here.
# Starts when x3-timing (now the 10 h FINN rebuild) has finished, each build alone.
# usage: systemd-run --user --unit=x3b-timing --collect -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-17 nice -n 19 ./x3b_retry.sh
B=/mnt/data6/finn_plus_work
T=$B/ablation/timing/unsw-nm
busy() { systemctl --user list-units --no-legend --state=active "x3-timing*" "x1*" "x15-*" "bpwr-*" 2>/dev/null | grep -q .; }
while busy; do sleep 60; done
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd $T
echo "x3b start $(date "+%F %T")" >> run_x3_night.log
export FINN_WORKERS=2
for d in hybrid@1000000 dense@1000000 hybrid@10000; do
  $B/paper_builds/run_build.sh $T/$d $B/worktrees/paper-rml >> run_x3_night.log 2>&1
done
echo "x3b done $(date "+%F %T")" >> run_x3_night.log
