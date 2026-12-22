#!/bin/bash
# X18 at a 2 ns clock target, for the main table, which has the scripted design at 2 ns. Waits for the 5 ns runs.
# X18 (2026-12-16): with the bias of the last layer inside the fused node (tree run/x18-fuse-bias), with minimal FIFOs at
# the boundaries (flowb, with the stitched-IP simulation as check) and without FIFOs (flowb_nf).
# X9 (2026-12-16): the same networks fused by the build flow itself (variant flow, tree run/x9-fused, stitched-IP RTL
# simulation against the integer network), to compare with the scripted L7. Derived from run_l12_unsw.sh.
# X2 (2026-12-16): the unfused levels of the stepwise ablation, in the style of jsc_chain/run_chain.sh:
#   L1 = one adder graph per layer, stream wrappers, minimal FIFOs (jsc_chain has it for the JSC networks)
#   L2 = L1 without FIFOs (steps hw_codegen + hw_ipgen instead of generate_hardware, as latency/build_*_unofifo.yaml)
# FINN+ build to the stitched IP with its RTL simulation as check (L1), place and route at 5 ns, latency testbench.
# usage: systemd-run --user --unit=x2-chain --collect -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_l12.sh
B=/mnt/data6/finn_plus_work; J=$B/jsc_chain; C=$B/ladder/chain
set +u; source $B/env.sh >/dev/null 2>&1
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="$PATH:/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin"
T=$B/worktrees/x18; export PYTHONPATH=$T/src:$T:$T/finn_xsi
while systemctl --user is-active -q x9-flowb.service; do sleep 20; done
mkdir -p $C; cd $C || exit 2
one() {
  n=$1; v=$2; mkdir -p $C/$n; cd $C/$n || return
  if [ ! -f model_int.onnx ]; then
    if [ -f $J/$n/model_int.onnx ]; then cp $J/$n/{model_int.onnx,input.npy,expected_output.npy} .
    else python $B/ladder/export_int_unsw.py $n $C/$n > export.log 2>&1 || { echo "$n: EXPORT FAILED"; return; }; tail -1 export.log; fi
  fi
  python3 - $J/base.yaml $v > build_$v.yaml <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["output_dir"] = f"out_{sys.argv[2]}"
c["enable_da_mvau"] = True
c["fuse_unrolled_layers"] = True  # run/x9-fused: the whole chain becomes one FusedLayers_rtl node
c["synth_clk_period_ns"] = 2.0
if sys.argv[2] == "flow2_nf":
    i = c["steps"].index("step_generate_hardware")
    c["steps"][i:i + 1] = ["step_hw_codegen", "step_hw_ipgen"]
    c.pop("verify_steps", None)
# every layer fully unrolled by an explicit folding: target_fps folds layers with more than 8191 weight bits
import json, os, numpy as np
z = np.load("/mnt/data6/finn_plus_work/jsc/nets/%s.npz" % os.path.basename(os.getcwd()))
L = int(z["n"]); f = {"Defaults": {}}
for i in range(L):
    o, n = z[f"w{i}"].shape
    f[f"MVAU_hls_{i}"] = {"PE": int(o), "SIMD": int(n)}
    if i < L - 1:
        f[f"Thresholding_rtl_{i}"] = {"PE": int(o)}
f["ElementwiseAdd_hls_0"] = {"PE": int(z[f"w{L - 1}"].shape[0])}
f.update({k.replace("_hls_", "_rtl_"): v for k, v in list(f.items()) if k.startswith("MVAU_hls")})  # this tree picks MVAU_rtl for some layers
json.dump(f, open("folding_full.json", "w"), indent=1)
c.pop("target_fps"); c["steps"].remove("step_target_fps_parallelization"); c["folding_config_file"] = "folding_full.json"
print(yaml.safe_dump(c, sort_keys=False))
PY
  s=$(date +%s)
  finn build build_$v.yaml model_int.onnx -b $C/$n/tmp_$v -n 2 -s --batch > log_$v.txt 2>&1; rc=$?
  echo "$rc $(( $(date +%s) - s ))" > result_$v.txt
  python3 -c "import json;d=json.load(open('out_$v/report/fused_layers.json'));print('$n fused:',[len(v['fused_nodes']) for v in d.values()])" || { echo "$n $v: NOTHING FUSED"; return; }
  [ -f out_$v/stitched_ip/all_verilog_srcs.txt ] || { echo "$n $v: BUILD FAILED rc $rc"; return; }
  $B/latency/synth_pw.sh syn_$v finn_design_wrapper ap_clk out_$v/stitched_ip/all_verilog_srcs.txt 2.0
  python3 $B/latency/tb_latency.py out_$v 1 1 > lat_$v.txt 2>&1
  echo "$n $v: build $(cat result_$v.txt), WNS $(cat syn_$v/wns.txt 2>/dev/null), $(head -1 lat_$v.txt)"
}
echo "chain start $(date "+%F %T")" >> run_flow2.log

for n in L_d1w8g_a4_s90 u4g_a4_s90_i8 d2w8_a4_s85_i8 N_h64_w2a2_s95 N_h64_w4a3_s95; do one $n flow2; one $n flow2_nf; done >> run_flow2.log 2>&1
echo "chain done $(date "+%F %T")" >> run_flow2.log
