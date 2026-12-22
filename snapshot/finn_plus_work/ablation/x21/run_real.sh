#!/bin/bash
# 2026-12-16: after the X17 controls: (1) the mixed UNSW-NB15 designs against the trained model on 40 test inputs (stitched-IP RTL simulation, tree x17),
# (2) X21, JSC at 200k to 10M FPS, N:M only / choice per layer / choice per run of layers, place and route with RTL check (tree x18). Two at a time.
# usage: systemd-run --user --unit=x9-jscpnr --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
while systemctl --user is-active -q x9-ctl.service; do sleep 20; done
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
B=/mnt/data6/finn_plus_work; cd $B/ablation/x21; echo "real start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} $B/scratch/memgate.sh 15 $B/paper_builds/run_build.sh {} $B/worktrees/x17 < ../x17/runs_verify.txt >> run.log 2>&1
for d in $(cat ../x17/runs_verify.txt); do echo "$(basename $d): $(ls $d/output/verification_output 2>/dev/null | grep -c SUCCESS) ok, $(ls $d/output/verification_output 2>/dev/null | grep -c FAIL) fail" >> run.log; done
xargs -P 2 -I{} $B/scratch/memgate.sh 15 $B/paper_builds/run_build.sh {} $B/worktrees/x18 < runs_real.txt >> run.log 2>&1
echo "real done $(date "+%F %T")" >> run.log
