#!/bin/bash
# X39: UNSW N:M only, seed 2, 2M FPS, placed again with the corrected price (tree x39), after x9-real35
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
export B=/mnt/data6/finn_plus_work; cd $B/ablation/x39
while systemctl --user is-active -q x9-real35.service; do sleep 60; done
echo "start $(date "+%F %T")" >> real.log
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x39; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
$B/scratch/memgate.sh 15 bash -c 'one "/mnt/data6/finn_plus_work/ablation/x39/real_nm_lane2@2000000"' >> real.log 2>&1
echo "done $(date "+%F %T")" >> real.log
