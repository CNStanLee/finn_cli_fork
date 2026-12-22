#!/bin/bash
# X6b (2026-12-17): ResNet-18 1:4 at 12k FPS on the U55C with the execution form chosen per layer, tree run/x25-compare. Estimate: 515k LUT and 2,074 RAMB18, N:M only 652k and 2,734,
# dense HLS stops at 6.1k FPS. First "est" (estimate only), then stitching once r18_hybrid_8k is done, then place and route once r18_hls_6k is done: never two large place and routes at a time.
# Starts only with 52 GB free on /mnt/data6: the SpLLMFPGA queues need 45 and a ResNet-18 build takes up to 7.
# usage: systemd-run --user --unit=r18-hybrid12 --collect -q -p MemoryMax=36G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_hybrid12.sh [est]
B=/mnt/data6/finn_plus_work; T=$B/worktrees/x25
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=5
cd $B/paper_builds; D=$PWD/r18_hybrid_12k; L=hybrid12.log
[ "$1" = est ] && { ./run_build.sh $B/ablation/x25/est_r18@12000 $T >> $L 2>&1; exit; }
echo "waiting $(date "+%F %T")" >> $L
while systemctl --user is-active -q r18-hybrid.service; do sleep 60; done
until [ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 52 ]; do sleep 300; done
$B/scratch/memgate.sh 25 true
echo "stitching start $(date "+%F %T"), $(df --output=avail -BG /mnt/data6 | tail -1) free" >> $L
./run_build.sh $D $T >> $L 2>&1
cp $D/result.txt $D/result_stitch.txt
grep -q "^0 " $D/result.txt || { echo "stitching failed, no place and route" >> $L; exit 1; }
while systemctl --user is-active -q x6-r18.service; do sleep 60; done
$B/scratch/memgate.sh 25 true
cp $D/build_ooc.yaml $D/build.yaml; echo "place and route $(date "+%F %T")" >> $L
./resume_ooc.sh $D $T >> $L 2>&1
echo "hybrid12 done $(date "+%F %T")" >> $L
