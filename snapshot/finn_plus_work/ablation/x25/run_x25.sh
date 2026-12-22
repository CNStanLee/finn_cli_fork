#!/bin/bash
# X25 (2026-12-17): the mixed UNSW-NB15 designs of X24 again. The merge of constant adders gave every threshold comparison a full carry chain (+54 cost units, +57 LUTs
# after place and route at 100k, 500k and 1M FPS); tree run/x25-compare leaves comparisons alone. The Verilog of all shift-activation designs (JSC) is the same on both trees
# (scratch/x25/same_x24.txt, same_x25.txt), so only these are repeated: the choice (estimates), then place and route with the RTL check on 40 test inputs.
# usage: systemd-run --user --unit=x9-unsw25 --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
B=/mnt/data6/finn_plus_work; cd $B/ablation/x25; echo "start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} $B/scratch/memgate.sh 12 $B/paper_builds/run_build.sh {} $B/worktrees/x25 < est.txt >> run.log 2>&1
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x25; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one; export B
xargs -P 2 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < runs_real.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
