#!/bin/bash
# usage: presynth.sh <build dir>: cell synthesis of its stitched design with bounded memory (presynth.tcl), log presynth.log in the build dir
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
V=$(python3 -c "
import sys
from qonnx.core.modelwrapper import ModelWrapper
print(ModelWrapper(sys.argv[1]).get_metadata_prop('vivado_stitch_proj'))" "$1/output/intermediate_models/step_create_stitched_ip.onnx" | tail -n 1)
[ -f "$V/finn_vivado_stitch_proj.xpr" ] || { echo "$(basename "$1"): no stitched project"; exit 3; }
cd "$V" || exit 2
/tools/Xilinx/Vivado/2022.2/bin/vivado -mode batch -nojournal -log "$1/presynth_vivado.log" -source /mnt/data6/finn_plus_work/paper_builds/presynth.tcl -tclargs "$V/finn_vivado_stitch_proj.xpr" > "$1/presynth.log" 2>&1
rc=$?
echo "$(basename "$1"): cell synthesis exit $rc $(date "+%F %T")"
exit $rc
