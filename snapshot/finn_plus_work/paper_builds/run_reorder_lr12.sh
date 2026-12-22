#!/bin/bash
# 2026-12-18 (X6 6e): ResNet-18 1:4 reordered (tree x41) at 12k FPS, same build.yaml and weights as r18_reorder_12k, but the folding search
# counts weight memories of up to 64 words as LUTRAM and builds them so (run_build_lr.sh). X44 estimate: MVAU 164,746 LUT (233,421 now),
# whole network about 236k LUT against 313,751 placed. Starts once r18-dense8 is past its layer generation (both at once could take 60 GB).
# usage: systemd-run --user --unit=r18-reorder-lr12 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
B=/mnt/data6/finn_plus_work; P=$B/paper_builds; cd $P; L=reorder_lr12.log; f=$P/r18_hls_8k/output/build_dataflow.log
echo "r18_reorder_lr_12k waiting $(date "+%F %T")" >> $L
while systemctl --user is-active -q r18-dense8 && ! grep -q "Running step: step_create_stitched_ip" $f 2>/dev/null; do sleep 60; done
echo "r18_reorder_lr_12k start $(date "+%F %T"), $(df -BG --output=avail /mnt/data6 | tail -n 1 | tr -d " ") free" >> $L
FINN_WORKERS=3 $B/scratch/memgate.sh 30 $P/run_build_lr.sh $P/r18_reorder_lr_12k $B/worktrees/x41 >> $L 2>&1
grep -c "fold_pilot:" r18_reorder_lr_12k/console.log | sed "s/^/distributed weight memories: /" >> $L
echo "r18_reorder_lr_12k done $(date "+%F %T")" >> $L
