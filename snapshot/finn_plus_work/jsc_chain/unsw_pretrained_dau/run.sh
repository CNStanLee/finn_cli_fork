#!/bin/bash
# UNSW-NB15 pretrained 2-bit model, unrolled DA chain (enable_da_mvau + da_mvau_unroll, as ablation da_unroll), 200 MFPS target (one frame per cycle at 5 ns)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/jsc_chain/unsw_pretrained_dau
python3 - <<'PY'
import yaml
c = yaml.safe_load(open("../base.yaml"))
c.update(output_dir="out_da", enable_da_mvau=True, da_mvau_unroll=True, target_fps=200000000, folding_config_file="folding_thr.json")
open("build_da.yaml", "w").write(yaml.safe_dump(c, sort_keys=False))
PY
start=$(date +%s)
finn build build_da.yaml model_int.onnx -b $PWD/tmp_da -n 2 -s --batch > log_da.txt 2>&1
echo "$? $(( $(date +%s) - start ))" > result_da.txt
[ -f out_da/stitched_ip/all_verilog_srcs.txt ] || exit 1
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn_da finn_design_wrapper ap_clk out_da/stitched_ip/all_verilog_srcs.txt 5.0
python3 /mnt/data6/finn_plus_work/latency/tb_latency.py out_da 1 1 > lat_da.txt 2>&1
echo "unsw dau: build $(cat result_da.txt), WNS $(cat syn_da/wns.txt 2>/dev/null), $(head -1 lat_da.txt)"
