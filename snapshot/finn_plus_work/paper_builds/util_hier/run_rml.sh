#!/bin/bash
# usage: run_rml.sh dense|1of4 ...  hierarchical utilization of the routed RadioML builds
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/paper_builds/util_hier
for b in "$@"; do
  dcp=$(ls /mnt/data6/finn_plus_work/pareto/rml/build_$b/FINN_TMP/vivado_stitch_proj_*/finn_design_routed.dcp)
  vivado -mode batch -nojournal -nolog -source hier.tcl -tclargs $dcp $PWD/rml_$b.rpt > rml_$b.log 2>&1
done
