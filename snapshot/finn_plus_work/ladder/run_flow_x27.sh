#!/bin/bash
# X27 (2026-12-17): the d2w8 network (JSC, 8-bit weights) at 2 ns with a smaller delay budget per stage (cut for 1.75 and 1.6 ns, alkaid budgets 2.19 and 2.0 instead of 2.5; the HGQ models needed 2.1): X26 showed that its 2.0 ns cut misses the clock with two or three of five placer directives.
# Same as run_flow_x24.sh otherwise; afterwards five placer directives on each new design (ablation/x26/pnr5.tcl, results in <design>/seeds/res.txt).
#   - UNSW with its 0/1 inputs as BINARY (1 bit) instead of UINT2, at 5 ns and 2 ns, with (io) and without (nf) boundary FIFOs
#   - d2w8_a4_s85_i8 missed 2 ns by 0.29 ns (two adders and a saturation in one stage): smaller delay budget per stage, through hls_clk_period_ns
# usage: systemd-run --user --unit=x9-flow27 --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; J=$B/jsc_chain; C=$B/ladder/x27
set +u; source $B/env.sh >/dev/null 2>&1
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="$PATH:/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin"
T=$B/worktrees/x24; export PYTHONPATH=$T/src:$T:$T/finn_xsi
export B J C
one() {  # net, clock of place and route, clock the stages are cut for, io|nf
  n=$1; clk=$2; hc=$3; m=$4; v=p${clk}_c${hc}_$m; D=$C/$n/$v; mkdir -p $D; cd $D || return
  python $B/ladder/export_int_unsw_b1.py $n $D > export.log 2>&1 || { echo "$n: EXPORT FAILED"; return; }
  grep -q ": 0 mismatches" export.log || { echo "$n: EXPORT MISMATCH"; return; }
  python3 - $J/base.yaml $n $clk $hc $m > build.yaml <<'PY'
import sys, yaml, json, numpy as np
base, net, clk, hc, m = sys.argv[1:]
c = yaml.safe_load(open(base))
c["output_dir"] = "out"
c["enable_da_mvau"] = c["fuse_unrolled_layers"] = True
c["synth_clk_period_ns"] = float(clk)
if hc != clk:
    c["hls_clk_period_ns"] = float(hc)
if m == "nf":
    i = c["steps"].index("step_generate_hardware")
    c["steps"][i:i + 1] = ["step_hw_codegen", "step_hw_ipgen"]
    c.pop("verify_steps", None)
z = np.load("/mnt/data6/finn_plus_work/jsc/nets/%s.npz" % net)
L = int(z["n"]); f = {"Defaults": {}}
for i in range(L):
    o, n = z[f"w{i}"].shape
    f[f"MVAU_hls_{i}"] = f[f"MVAU_rtl_{i}"] = {"PE": int(o), "SIMD": int(n)}
    if i < L - 1:
        f[f"Thresholding_rtl_{i}"] = {"PE": int(o)}
f["ElementwiseAdd_hls_0"] = {"PE": int(z[f"w{L - 1}"].shape[0])}
json.dump(f, open("folding_full.json", "w"), indent=1)
c.pop("target_fps"); c["steps"].remove("step_target_fps_parallelization"); c["folding_config_file"] = "folding_full.json"
print(yaml.safe_dump(c, sort_keys=False))
PY
  s=$(date +%s); finn build build.yaml model_int.onnx -b $D/tmp -n 2 -s --batch > log.txt 2>&1; rc=$?
  [ -f out/stitched_ip/all_verilog_srcs.txt ] || { echo "$n $v: BUILD FAILED rc $rc"; return; }
  python3 -c "import json;d=json.load(open('out/report/fused_layers.json'));assert d;print('$n $v fused',[(len(x['fused_nodes']),x['da_cost'],x['da_latency_cycles']) for x in d.values()])" || { echo "$n $v: NOTHING FUSED"; return; }
  $B/latency/synth_pw.sh syn finn_design_wrapper ap_clk out/stitched_ip/all_verilog_srcs.txt $clk > syn.log 2>&1
  mkdir -p seeds; (cd seeds && vivado -mode batch -nojournal -log vivado.log -source $B/ablation/x26/pnr5.tcl -tclargs $D/seeds finn_design_wrapper ap_clk $D/out/stitched_ip/all_verilog_srcs.txt $clk Default Explore ExtraNetDelay_high AltSpreadLogic_high EarlyBlockPlacement > /dev/null 2>&1)
  python3 $B/latency/tb_latency.py out 1 1 > lat.txt 2>&1
  echo "$n $v: build rc $rc $(( $(date +%s) - s ))s, WNS $(cat syn/wns.txt 2>/dev/null), check $(ls out/verification_output 2>/dev/null | tr '\n' ' '), $(head -1 lat.txt), seeds $(tr '\n' ';' < seeds/res.txt)"
}
export -f one
mkdir -p $C; echo "x27 start $(date "+%F %T")" >> $C/run.log
xargs -P 2 -L 1 $B/scratch/memgate.sh 15 bash -c 'one "$@"' _ >> $C/run.log 2>&1 <<'R'
d2w8_a4_s85_i8 2.0 1.75 io
d2w8_a4_s85_i8 2.0 1.75 nf
d2w8_a4_s85_i8 2.0 1.6 io
d2w8_a4_s85_i8 2.0 1.6 nf
R
echo "x27 done $(date "+%F %T")" >> $C/run.log
