#!/bin/bash
# X9 (2026-12-16): the UNSW-NB15 1:4 model (auto mode, as X13) built from the merged tree run/x9-fused with
# fuse_unrolled_layers, against the same build without fusion (modesel/auto@5000000, timing/unsw-nm/hybrid@1000000).
# Waits for the ladder queue. fused@... = on, nofuse@5000000 = same tree, switch off.
# usage: systemd-run --user --unit=x9-fused --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./queue_x9.sh
B=/mnt/data6/finn_plus_work; cd $B/ablation/x9 || exit 2
while systemctl --user is-active -q x2-ladder.service; do sleep 20; done
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
export FINN_WORKERS=2
echo "x9 start $(date "+%F %T")" >> run.log
printf "%s\n" $PWD/fused@5000000 $PWD/nofuse@5000000 $PWD/fused@1000000 | xargs -P 2 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/x9-fused >> run.log 2>&1
echo "x9 done $(date "+%F %T")" >> run.log
