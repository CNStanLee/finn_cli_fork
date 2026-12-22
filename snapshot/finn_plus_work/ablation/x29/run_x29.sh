#!/bin/bash
# X29 (2026-12-17): why the mixed ResNet-18 at 8k FPS saves no block RAM. 1) memories that synthesis infers for memstream.sv over depth and width (memsweep.tcl);
# 2) where the four fused layers of r18_hybrid_8k spend 17 % more LUTs than estimated (hierarchical report of the routed design).
# usage: systemd-run --user --unit=x9-memsweep --collect -q -p MemoryMax=16G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; D=$B/ablation/x29; set +u; source $B/env.sh > /dev/null 2>&1; cd $D || exit 2
L=$B/worktrees/x25/finn-rtllib; P=xcu55c-fsvh2892-2L-e
echo "start $(date "+%F %T")" >> run.log
sweep() { mkdir -p $1; (cd $1 && vivado -mode batch -nojournal -log vivado.log -source ../memsweep.tcl -tclargs $D/$1.txt $P $L $2 $3 > /dev/null 2>&1; echo "$1 rc $? $(date "+%F %T")" >> ../run.log); }
sweep low 12,16,20,24,27,28,29,30,32,33,40 9,16,33,65,129,257,513,961,1921,3073 &
sweep high 48,55,64,65,80,96,103,128,192,256,477 9,16,33,65,129,257,513,961,1921 &
vivado -mode batch -nojournal -log fused.log -source fused_hier.tcl -tclargs $B/paper_builds/util_hier/x6/r18_hybrid_8k.dcp $D/fused.rpt > /dev/null 2>&1; echo "fused rc $? $(date "+%F %T")" >> run.log
wait
echo "done $(date "+%F %T")" >> run.log
