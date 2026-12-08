#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/paper_builds/util_hier
for b in mnv1_dense mnv1_1of4; do
  dcp=$(ls /mnt/data6/finn_plus_work/paper_builds/$b/FINN_TMP/vivado_stitch_proj_*/finn_design_routed.dcp | head -1)
  vivado -mode batch -nojournal -nolog -source hier.tcl -tclargs $dcp $PWD/$b.rpt > $b.log 2>&1 &
done
wait
