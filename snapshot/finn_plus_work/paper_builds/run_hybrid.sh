#!/bin/bash
# 2026-12-16: ResNet-18 1:4 at 8k FPS on the U55C with the execution form chosen per layer (N:M units and fused adder graphs), next to the
# N:M-only build r18_1of4_8k of X6: same model, same target, tree run/x9-fused (= run/x6-r18 + fusion). Up to the stitched IP first; the
# place and route starts after the one of r18_1of4_8k, so that two large ones never share the memory.
# usage: systemd-run --user --unit=r18-hybrid --collect -q -p MemoryMax=36G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_hybrid.sh
B=/mnt/data6/finn_plus_work
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
export FINN_WORKERS=5
cd $B/paper_builds; D=$PWD/r18_hybrid_8k
echo "hybrid start $(date "+%F %T")" >> hybrid.log
./run_build.sh $D $B/worktrees/x9-fused >> hybrid.log 2>&1
cp $D/result.txt $D/result_stitch.txt
grep -q "^0 " $D/result.txt || { echo "stitching failed, no place and route" >> hybrid.log; exit 1; }
until grep -q "^r18_1of4_8k: exit" x6.log; do sleep 60; done
cp $D/build_ooc.yaml $D/build.yaml
echo "hybrid place and route $(date "+%F %T")" >> hybrid.log
./resume_ooc.sh $D $B/worktrees/x9-fused >> hybrid.log 2>&1
echo "hybrid done $(date "+%F %T")" >> hybrid.log
