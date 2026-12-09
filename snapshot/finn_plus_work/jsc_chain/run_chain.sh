#!/bin/bash
# Copyright (C) 2026, Changhong Li
# One unfused chain of the Fig. 2 ladder (HiPEAC, 2026-12-09). usage: run_chain.sh NET VAR
#   VAR = uns: unstructured sparsity without DA: HLS MVAU per layer, constant (embedded) weights left to HLS and
#              synthesis, LUT multipliers, standalone thresholds, minimal FIFOs (the FlowSparse prototype style)
#   VAR = da:  DA without fusion: one da4ml core per layer (enable_da_mvau), standalone thresholds, minimal FIFOs
# then place and route (5 ns, ZCU104, OOC) and the latency testbench (xsim, idle design, one frame)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
J=/mnt/data6/finn_plus_work/jsc_chain; NET=$1; VAR=$2; D=$J/$NET
cd "$D" || exit 2
python3 - "$J/base.yaml" "$VAR" > build_$VAR.yaml <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["output_dir"] = f"out_{sys.argv[2]}"
if sys.argv[2] == "da":
    c["enable_da_mvau"] = True
else:
    c["specialize_layers_config_file"] = "/mnt/data6/finn_plus_work/jsc_chain/specialize_hls.json"
    c["folding_config_file"] = "/mnt/data6/finn_plus_work/jsc_chain/folding_embedded.json"
print(yaml.safe_dump(c, sort_keys=False))
PY
start=$(date +%s)
finn build build_$VAR.yaml model_int.onnx -b $D/tmp_$VAR -n 2 -s --batch > log_$VAR.txt 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result_$VAR.txt
[ -f out_$VAR/stitched_ip/all_verilog_srcs.txt ] || { echo "$NET $VAR: build failed rc $rc"; exit 1; }
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn_$VAR finn_design_wrapper ap_clk out_$VAR/stitched_ip/all_verilog_srcs.txt 5.0
python3 /mnt/data6/finn_plus_work/latency/tb_latency.py out_$VAR 1 1 > lat_$VAR.txt 2>&1
echo "$NET $VAR: build $(cat result_$VAR.txt), WNS $(cat syn_$VAR/wns.txt 2>/dev/null), $(head -1 lat_$VAR.txt)"
