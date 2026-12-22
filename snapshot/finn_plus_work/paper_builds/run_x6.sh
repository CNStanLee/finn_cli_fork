#!/bin/bash
# X6 (2026-12-16): ResNet-18 near the limit of the U55C, through stitched IP and OOC place and route, one after the other:
# 1:4 (fine-tuned) at 8k FPS (estimated 55% of the block RAM), then dense with the default HLS matrix unit at 6k FPS, the
# highest target estimated to fit (91% of the block RAM; 7k needs 133%). Source tree x6-r18 (paper-rml2 plus the throttled FIFO sizing).
# usage: systemd-run --user --unit=x6-r18 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x6.sh
B=/mnt/data6/finn_plus_work
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
export FINN_WORKERS=2
cd $B/paper_builds
for d in r18_1of4_8k r18_hls_6k; do
  free=$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)
  [ "$free" -lt 30 ] && { echo "only ${free}G free, stopping before $d" >> x6.log; exit 1; }
  echo "$d start $(date "+%F %T")" >> x6.log
  ./run_build.sh $PWD/$d $B/worktrees/x6-r18 >> x6.log 2>&1
done
echo "x6 done $(date "+%F %T")" >> x6.log
