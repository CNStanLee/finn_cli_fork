#!/bin/bash
# two estimates one after the other, tree x36 (read only); the paper_builds controls use the same weights without the reordering
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd /mnt/data6/finn_plus_work/ablation/perm36
for d in est_nm_p36 est_mix_p36; do FINN_WORKERS=2 ../../paper_builds/run_build.sh $PWD/$d@12000 /mnt/data6/finn_plus_work/worktrees/x36 >> run.log 2>&1; done
