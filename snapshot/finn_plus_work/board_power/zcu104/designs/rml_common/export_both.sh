#!/bin/bash
set -e
source /tools/Xilinx/Vivado/2022.2/settings64.sh
Z=/mnt/data6/finn_plus_work/board_power/zcu104
cd $Z/build
vivado -mode batch -nojournal -log $Z/build/rml_ours/export_netlist.log -source $Z/designs/rml_common/export_netlist.tcl -tclargs /mnt/data6/finn_plus_work/pareto/rml/build_1of4_ft4/FINN_TMP/vivado_stitch_proj_bgq1i9a2/finn_design_routed.dcp $Z/designs/rml_ours/netlist
vivado -mode batch -nojournal -log $Z/build/rml_finn/export_netlist.log -source $Z/designs/rml_common/export_netlist.tcl -tclargs /mnt/data6/finn_plus_work/pareto/rml/build_dense/FINN_TMP/vivado_stitch_proj_sksq8p7d/finn_design_routed.dcp $Z/designs/rml_finn/netlist
