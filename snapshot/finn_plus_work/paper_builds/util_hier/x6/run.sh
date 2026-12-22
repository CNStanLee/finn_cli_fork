#!/bin/bash
# 2026-12-17: hierarchical utilization of the two 8k FPS builds of X6, to see per node why the estimated 22 % block RAM saving of the mix became 2 %
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh > /dev/null 2>&1; cd $B/paper_builds/util_hier/x6 || exit 2
for n in r18_hybrid_8k r18_1of4_8k; do
  [ -f $n.dcp ] || tar -I zstd -xf ../../$n/FINN_TMP.tar.zst -O --wildcards "FINN_TMP/vivado_stitch_proj_ocwgmciu/finn_design_routed.dcp" > $n.dcp
  $B/scratch/memgate.sh 25 vivado -mode batch -nojournal -log $n.log -source ../hier.tcl -tclargs $n.dcp $n.rpt > /dev/null 2>&1; echo "$n rc $? $(date "+%F %T")" >> run.log
done
