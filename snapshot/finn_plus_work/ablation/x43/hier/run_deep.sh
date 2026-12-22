#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
H=/mnt/data6/finn_plus_work/ablation/x43/hier; cd $H
for n in x34_real_nm_UNSW_1of4_2000000 x43_real_nm_UNSW_1of4_2000000 x35_real_nm_lane0_2000000; do
  vivado -mode batch -nojournal -nolog -source $H/deep.tcl -tclargs $H/$n/finn_design_routed.dcp $H/$n.deep.rpt > $H/$n.deep.log 2>&1; echo "$n deep exit $?"
done
