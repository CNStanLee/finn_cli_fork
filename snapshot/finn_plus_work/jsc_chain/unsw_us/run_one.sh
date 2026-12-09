#!/bin/bash
# Copyright (C) 2026, Changhong Li
# Proposed (fused) designs of one fine-tuned UNSW-NB15 model (HiPEAC Fig. 2, 2026-12-09): streamline to the integer
# model (as cybsec_trained_int.onnx, reproduced bit for bit), then the fused DA graph (latency/fused.py) and the fused
# constant-weight logic left to synthesis (latency/synfused.py), each checked by RTL simulation against numpy and
# placed and routed at 5 ns on the ZCU104.   usage: run_one.sh NAME   (model: accuracy/unsw/<...>/unsw_NAME_ft.onnx)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
W=/mnt/data6/finn_plus_work/jsc_chain/unsw_us; L=/mnt/data6/finn_plus_work/latency; n=$1
cd $W
case $n in dense) M=/mnt/data6/finn_plus_work/accuracy/unsw/unsw_dense_ft.onnx ;;
           *) M=/mnt/data6/finn_plus_work/accuracy/unsw/unstructured/unsw_${n}_ft.onnx ;; esac
sed "s#output_dir: out_streamline_pre#output_dir: out_$n#" build_streamline.yaml > build_$n.yaml
finn build build_$n.yaml $M -b $W/tmp_$n -n 1 -s --batch > log_$n.txt 2>&1
cp out_$n/intermediate_models/step_streamline.onnx ${n}_int.onnx || exit 1
python $L/fused.py ${n}_int.onnx fused_$n 5.0 > fused_$n.log 2>&1
python $L/sim_fused.py ${n}_int.onnx fused_$n > sim_fused_$n.log 2>&1
$L/synth_pw.sh synth_fused_$n top ap_clk fused_$n/files.txt 5.0
python $L/synfused.py ${n}_int.onnx synfused_$n > synfused_$n.log 2>&1
python $L/sim_fused.py ${n}_int.onnx synfused_$n > sim_synfused_$n.log 2>&1
$L/synth_pw.sh synth_synfused_$n top ap_clk synfused_$n/files.txt 5.0
echo "$n done"
