#!/bin/bash
# Copyright (C) 2026, Changhong Li
# FINN flow on the unpruned pretrained UNSW-NB15 MLP (W2A2, 600-64-64-64-1), same recipe as run_uns2.sh for JSC
# (2026-12-09): every layer an HLS MVAU, fully unrolled by an explicit folding config (PE = rows, SIMD = columns),
# weights embedded as constants, LUT multipliers, standalone thresholds, minimal FIFOs; then place and route at 2 ns
# and the latency testbench. Run alone: it is the build-time reference of Table II in the same tool version as JSC
# (the 6.76 h in the table came from an archived build with the original FINN of July 2025).
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
J=/mnt/data6/finn_plus_work/jsc_chain; D=$J/unsw_pretrained_uns
cd "$D" || exit 2
python3 - "$J/base.yaml" <<'PY'
import sys, json, yaml
shape = [(64, 600), (64, 64), (64, 64), (1, 64)]          # (rows = PE, columns = SIMD) of the four layers
f = {"Defaults": {}}
for i, (o, n) in enumerate(shape):
    f[f"MVAU_hls_{i}"] = {"PE": o, "SIMD": n, "mem_mode": "internal_embedded", "resType": "lut"}
    f[f"Thresholding_rtl_{i}"] = {"PE": o}
json.dump(f, open("folding_uns.json", "w"), indent=1)
c = yaml.safe_load(open(sys.argv[1]))
c["output_dir"] = "out_uns"
c.pop("target_fps")
c["steps"].remove("step_target_fps_parallelization")
c["specialize_layers_config_file"] = "/mnt/data6/finn_plus_work/jsc_chain/specialize_hls.json"
c["folding_config_file"] = "folding_uns.json"
open("build_uns.yaml", "w").write(yaml.safe_dump(c, sort_keys=False))
PY
rm -rf out_uns tmp_uns syn_uns
start=$(date +%s)
finn build build_uns.yaml model_int.onnx -b $D/tmp_uns -n 2 -s --batch > log_uns.txt 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result_uns.txt
[ -f out_uns/stitched_ip/all_verilog_srcs.txt ] || { echo "unsw_pretrained uns: build failed rc $rc after $(( $(date +%s) - start )) s"; exit 1; }
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn_uns finn_design_wrapper ap_clk out_uns/stitched_ip/all_verilog_srcs.txt 2.0
python3 /mnt/data6/finn_plus_work/latency/tb_latency.py out_uns 1 1 > lat_uns.txt 2>&1
echo "unsw_pretrained uns: build $(cat result_uns.txt), WNS $(cat syn_uns/wns.txt 2>/dev/null), $(head -1 lat_uns.txt)"
