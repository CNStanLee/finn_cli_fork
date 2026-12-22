#!/bin/bash
# X6b (2026-12-17 04:00): ResNet-18 1:4 at 12k FPS on the U55C, execution form chosen per layer (r18_hybrid_12k), then N:M units only (r18_1of4_12k), both on tree run/x33-calibrated.
# Replaces run_hybrid12.sh. At 8k FPS the mix was no gain after place and route (340,698 LUT, 1,260 RAMB18 against 328,946, 1,290): the estimates had counted 86 RAMB18 for weight memories of 24 words
# that synthesis puts into LUTs. With that corrected and the LUT estimates calibrated (X31) they are 565,510 LUT for the mix and 611,968 for N:M only, 1,349 RAMB18 both.
# Starts with 48 GB free on /mnt/data6 (the SpLLMFPGA queues need 45, a build takes up to 7, and packing r18_hls_6k frees 5 in between), never two large place and routes at a time.
# usage: systemd-run --user --unit=r18-hybrid12 --collect -q -p MemoryMax=36G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_12k.sh
B=/mnt/data6/finn_plus_work; T=$B/worktrees/x33
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=5
cd $B/paper_builds; L=hybrid12.log
for d in r18_hybrid_12k r18_1of4_12k; do
  D=$PWD/$d; echo "$d waiting $(date "+%F %T")" >> $L
  until [ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 48 ]; do sleep 120; done
  $B/scratch/memgate.sh 25 true
  echo "$d stitching start $(date "+%F %T"), $(df --output=avail -BG /mnt/data6 | tail -1) free" >> $L
  cp $D/build_stitch.yaml $D/build.yaml; ./run_build.sh $D $T >> $L 2>&1
  cp $D/result.txt $D/result_stitch.txt
  grep -q "^0 " $D/result.txt || { echo "$d: stitching failed, no place and route" >> $L; continue; }
  while systemctl --user is-active -q x6-r18.service; do sleep 60; done
  $B/scratch/memgate.sh 25 true
  cp $D/build_ooc.yaml $D/build.yaml; echo "$d place and route $(date "+%F %T")" >> $L
  ./resume_ooc.sh $D $T >> $L 2>&1
  echo "$d done $(date "+%F %T")" >> $L
done
