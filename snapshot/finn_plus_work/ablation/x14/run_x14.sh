#!/bin/bash
# X14 (2026-12-16): spread of Fmax over placements for ResNet-18 on the U55C: the post-synthesis netlists of the two bitstream
# builds (1:4 fine-tuned and dense HLS, paper_builds/r18_*_u55c) placed and routed out of context with five placer
# directives (Vivado has no placement seed) at 4 ns. One at a time; waits for 24 GB of free memory before each run.
# usage: systemd-run --user --unit=x14-seeds --collect -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x14.sh
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh >/dev/null 2>&1
cd $B/ablation/x14 || exit 2
while systemctl --user is-active -q x2-next.service; do sleep 60; done
echo "x14 start $(date "+%F %T")" >> run.log
for p in Default Explore ExtraNetDelay_high AltSpreadLogic_high EarlyBlockPlacement; do for d in r18_1of4_ft_u55c r18_dense_u55c; do
  until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 24 ]; do sleep 120; done
  o=$PWD/${d}_$p; mkdir -p $o; s=$(date +%s)
  vivado -mode batch -nojournal -log $o/vivado.log -source pnr.tcl -tclargs $(ls $B/paper_builds/$d/FINN_TMP/vivado_stitch_proj_*/StreamingDataflowPartition_1.dcp) $o 4.0 $p Default > /dev/null 2>&1
  echo "$d $p: rc $? $(( $(date +%s) - s ))s WNS $(cat $o/wns.txt 2>/dev/null) WHS $(cat $o/whs.txt 2>/dev/null) peak $(grep -o 'peak = [0-9.]*' $o/vivado.log | cut -d' ' -f3 | sort -n | tail -1) MB" >> run.log
done; done
echo "x14 done $(date "+%F %T")" >> run.log
