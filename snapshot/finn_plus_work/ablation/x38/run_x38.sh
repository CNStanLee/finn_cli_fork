#!/bin/bash
# X38 (2026-12-17): estimates of make_x38.py, two at a time, the DSP weight is the name of the parent folder
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
export B=/mnt/data6/finn_plus_work; cd $B/ablation/x38; echo "start $(date "+%F %T")" >> run.log
one() { w=$(basename $(dirname $1)); export DSP_IN_LUTS=${w#w}; echo "$w $($B/paper_builds/run_build.sh $1 $B/worktrees/x38)"; }
export -f one
xargs -P 2 -I{} bash -c 'one {}' < est.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
