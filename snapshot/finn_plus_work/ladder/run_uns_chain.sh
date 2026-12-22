#!/bin/bash
# Copyright (C) 2026, Changhong Li
# "Unstructured sparsity without DA" chain of the Fig. 2 ladder (HiPEAC, 2026-12-09), fixed: every layer fully unrolled
# by an explicit folding config (PE = rows, SIMD = columns; target_fps would cap HLS MVAUs at 8191-bit weight streams and
# fold them), weights embedded as constants (internal_embedded) so HLS and synthesis drop the zero weights, LUT
# multipliers, standalone thresholds, minimal FIFOs; then place and route (5 ns) and the latency testbench.
# usage: run_uns2.sh NET
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
J=/mnt/data6/finn_plus_work/jsc_chain; NET=$1; D=/mnt/data6/finn_plus_work/ladder/chain/$NET; VAR=uns
[ -n "$NET" ] && cd "$D" || exit 2
python3 - "$J/base.yaml" "$NET" <<'PY'
import sys, json, yaml, numpy as np
z = np.load(f"/mnt/data6/finn_plus_work/jsc/nets/{sys.argv[2]}.npz")
L = int(z["n"])
f = {"Defaults": {}}
for i in range(L):
    o, n = z[f"w{i}"].shape
    f[f"MVAU_hls_{i}"] = {"PE": int(o), "SIMD": int(n), "mem_mode": "internal_embedded", "resType": "lut"}
    if i < L - 1:
        f[f"Thresholding_rtl_{i}"] = {"PE": int(o)}
f["ElementwiseAdd_hls_0"] = {"PE": int(z[f"w{L - 1}"].shape[0])}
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
[ -f out_uns/stitched_ip/all_verilog_srcs.txt ] || { echo "$NET uns: build failed rc $rc"; exit 1; }
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn_uns finn_design_wrapper ap_clk out_uns/stitched_ip/all_verilog_srcs.txt 5.0
python3 /mnt/data6/finn_plus_work/latency/tb_latency.py out_uns 1 1 > lat_uns.txt 2>&1
echo "$NET uns: build $(cat result_uns.txt), WNS $(cat syn_uns/wns.txt 2>/dev/null), $(head -1 lat_uns.txt)"
