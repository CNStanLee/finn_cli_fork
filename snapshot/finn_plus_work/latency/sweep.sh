#!/bin/bash
# Clock-target sweep of the fused prototypes: RTL simulation, then out-of-context implementation, two at a time.
cd /mnt/data6/finn_plus_work/latency
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
one() { # model, fused dir, period
  python sim_fused.py "$1" "$2" >> sweep.log 2>&1
  ./synth.sh "synth_${2#fused_}" top ap_clk "$2/files.txt" "$3" >> sweep.log 2>&1
}
( one cybsec_trained_int.onnx fused_cybsec_c5.0 5.0; one jsc_w4w2a2_int.onnx fused_jsc_w4w2a2_c2.5 2.5; one jsc_w4a4_int.onnx fused_jsc_w4a4_c2.5 2.5 ) &
( one cybsec_trained_int.onnx fused_cybsec_c2.0 2.0; one jsc_w4w2a2_int.onnx fused_jsc_w4w2a2_c1.25 1.25; one jsc_w4a4_int.onnx fused_jsc_w4a4_c1.25 1.25 ) &
wait
echo done > sweep.done
