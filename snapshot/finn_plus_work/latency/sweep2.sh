#!/bin/bash
# The synthesiser-optimised versions of the fused networks: RTL simulation, then implementation at 5 ns.
cd /mnt/data6/finn_plus_work/latency
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
one() { python sim_fused.py "$1" "$2" >> sweep2.log 2>&1; ./synth.sh "synth_$2" top ap_clk "$2/files.txt" "$3" >> sweep2.log 2>&1; }
( one cybsec_trained_int.onnx synfused_cybsec_trained 5.0 ) &
( one jsc_w4w2a2_int.onnx synfused_jsc_w4w2a2 5.0; one jsc_w4a4_int.onnx synfused_jsc_w4a4 5.0 ) &
wait
echo done > sweep2.done
