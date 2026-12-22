#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; cd /mnt/data6/finn_plus_work/paper_builds/util_hier/x6
for b in r18_reorder_lr_12k r18_hls_8k; do dcp=$(ls ../../$b/FINN_TMP/vivado_stitch_proj_*/finn_design_routed.dcp 2>/dev/null | head -1); [ -n "$dcp" ] || { echo "$b: no checkpoint" >> run.log; continue; }
  vivado -mode batch -nojournal -nolog -source ../hier.tcl -tclargs $dcp $PWD/$b.rpt > $b.log 2>&1; echo "$b rc $? $(date +%T)" >> run.log; done
