#!/bin/bash
# X6d (2026-12-18): dense ResNet-18 (HLS matrix units, as r18_hls_6k and r18_hls_12k) at 8k FPS on the U55C, the same target as r18_1of4_8k,
# r18_hybrid_8k and r18_reorder_8k: the dense point of the 8k comparison. Same flow as run_dense12b.sh (stitch, bounded cell synthesis, OOC).
# Starts after r18-reorder12 and r18-reorder8, with 56 GB free on /mnt/data6 (the SpLLMFPGA queues need 45 free).
# usage: systemd-run --user --unit=r18-dense8 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; T=$B/worktrees/x34
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd $B/paper_builds; L=dense8.log; R=$PWD/r18_hls_8k
echo "r18_hls_8k waiting $(date "+%F %T")" >> $L
while systemctl --user is-active -q r18-reorder12.service || systemctl --user is-active -q r18-reorder8.service; do sleep 60; done
until [ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 56 ]; do sleep 120; done
$B/scratch/memgate.sh 25 true
echo "r18_hls_8k stitching start $(date "+%F %T"), $(df --output=avail -BG /mnt/data6 | tail -1) free" >> $L
cp $R/build_stitch.yaml $R/build.yaml; ./run_build.sh $R $T >> $L 2>&1; cp $R/result.txt $R/result_stitch.txt
grep -q "^0 " $R/result.txt || { echo "r18_hls_8k: stitching failed, no place and route" >> $L; exit 1; }
$B/scratch/memgate.sh 25 true
cp $R/build_ooc.yaml $R/build.yaml; echo "r18_hls_8k place and route $(date "+%F %T")" >> $L
./presynth.sh $R >> $L 2>&1 || { echo "r18_hls_8k: cell synthesis failed, no place and route" >> $L; exit 1; }  # bounded memory, see presynth.tcl
./resume_ooc.sh $R $T >> $L 2>&1
grep -q "^0 " $R/result.txt || { echo "r18_hls_8k: place and route failed" >> $L; exit 1; }
echo "r18_hls_8k done $(date "+%F %T")" >> $L
