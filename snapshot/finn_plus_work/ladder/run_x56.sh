#!/bin/bash
# X56 (2026-12-22): one generator version and one basis for Fig. 16(a), Fig. 17 and Tables 13 and 14 of the journal version, tree run/x24-merge
#   flow NET EXPORT  complete accelerator (boundary FIFOs, RTL check) at 5 ns of an integer network: the JSC networks on the accuracy front, and the two UNSW
#                    networks with their 0/1 inputs as UINT2 (EXPORT = u2) like the chains of FINN+, whose HLS unit has no 1-bit inputs
#   hgq NET CLK      the same for an HGQ model (as hgq/run_x24.sh)
#   core DIR NAME CLK  the adder graph inside a finished complete accelerator, placed alone
#   lad NET LEVEL    steps L3 and L4 of Fig. 17 for an UNSW network with UINT2 inputs (copy of the network with ib = 2), as run_ladder.sh
# usage: systemd-run --user --unit=x56-flow --collect -q -p MemoryMax=14G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
export B=/mnt/data6/finn_plus_work; export J=$B/jsc_chain H=$B/hgq C=$B/ladder/x56
set +u; source $B/env.sh >/dev/null 2>&1
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="$PATH:/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin"
export T=$B/worktrees/x24
res() { l=$(grep -E "^\| CLB LUTs" $1/util.rpt | head -1 | awk -F"|" '{print $3}' | tr -d " "); f=$(grep -E "^\| CLB Registers" $1/util.rpt | head -1 | awk -F"|" '{print $3}' | tr -d " "); echo "LUT $l FF $f WNS $(cat $1/wns.txt)"; }
flow() {
  export PYTHONPATH=$T/src:$T:$T/finn_xsi; n=$1; e=$2; D=$C/flow_${n}_$e; mkdir -p $D; cd $D || return
  python $B/ladder/export_int_unsw$([ $e = b1 ] && echo _b1).py $n $D > export.log 2>&1 || { echo "flow $n $e: EXPORT FAILED"; return; }
  grep -q ": 0 mismatches" export.log || { echo "flow $n $e: EXPORT MISMATCH"; return; }
  python3 - $J/base.yaml $n > build.yaml <<'PY'
import sys, yaml, json, numpy as np
c = yaml.safe_load(open(sys.argv[1])); z = np.load("/mnt/data6/finn_plus_work/jsc/nets/%s.npz" % sys.argv[2])
c["output_dir"] = "out"; c["enable_da_mvau"] = c["fuse_unrolled_layers"] = True; c["synth_clk_period_ns"] = 5.0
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
  finn build build.yaml model_int.onnx -b $D/tmp -n 2 -s --batch > log.txt 2>&1; rc=$?
  [ -f out/stitched_ip/all_verilog_srcs.txt ] || { echo "flow $n $e: BUILD FAILED rc $rc"; return; }
  $B/latency/synth_pw.sh syn finn_design_wrapper ap_clk out/stitched_ip/all_verilog_srcs.txt 5.0 > syn.log 2>&1
  python3 $B/latency/tb_latency.py out 1 1 > lat.txt 2>&1
  echo "flow $n $e: rc $rc $(res syn) graph cycles $(python3 -c "import json;print([x['da_latency_cycles'] for x in json.load(open('out/report/fused_layers.json')).values()])") check $(ls out/verification_output 2>/dev/null | tr '\n' ' ') $(head -1 lat.txt)"
}
hgq() {
  export PYTHONPATH=$T/src:$T:$T/finn_xsi; n=$1; clk=$2; D=$C/hgq_${n}_$clk; mkdir -p $D; cd $D || return
  python $H/x20_convert.py $H/picks/$n.keras $D jsc $clk > convert.log 2>&1 || { echo "hgq $n: CONVERT FAILED $(tail -1 convert.log | cut -c1-200)"; return; }
  grep -q " 0 mismatches" convert.log || { echo "hgq $n: CONVERT MISMATCH $(tail -1 convert.log)"; return; }
  sed "s/^synth_clk_period_ns:.*/synth_clk_period_ns: $clk/" $H/x24/f7476_5.0/build.yaml > build.yaml
  finn build build.yaml model.onnx -b $D/tmp -n 2 -s --batch > log.txt 2>&1; rc=$?
  [ -f out/stitched_ip/all_verilog_srcs.txt ] || { echo "hgq $n: BUILD FAILED rc $rc"; return; }
  $B/latency/synth_pw.sh syn finn_design_wrapper ap_clk out/stitched_ip/all_verilog_srcs.txt $clk > syn.log 2>&1
  python3 $B/latency/tb_latency.py out 1 1 > lat.txt 2>&1
  echo "hgq $n $clk: $(tail -1 convert.log); rc $rc $(res syn) check $(ls out/verification_output 2>/dev/null | grep -c SUCCESS) ok $(ls out/verification_output 2>/dev/null | grep -c FAIL) fail $(head -1 lat.txt)"
}
core() {
  s=$1; n=$2; clk=$3; D=$C/core_$n; mkdir -p $D/hdl; cd $D || return
  if [ -d $s/tmp ]; then cp $s/tmp/code_gen_ipgen_FusedLayers_rtl_0_*/FusedLayers_rtl_0_da_core*.v hdl/
  else tar -I zstd -xf $s/tmp.tar.zst -C hdl --strip-components=2 --wildcards "tmp/code_gen_ipgen_FusedLayers_rtl_0_*/FusedLayers_rtl_0_da_core*.v"; fi
  rm -f hdl/FusedLayers_rtl_0_da_core_wrapper.v; ls -d $D/hdl/*.v > files.txt
  $B/latency/synth_pw.sh syn FusedLayers_rtl_0_da_core clk files.txt $clk > syn.log 2>&1
  echo "core $n $clk: $(res syn) graph cycles $(python3 -c "import json;print([x['da_latency_cycles'] for x in json.load(open('$s/out/report/fused_layers.json')).values()])")"
}
lad() {
  export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork; n=$1; l=$2; D=$C/lad_${n}_$l; z=$C/${n}_u2.npz; mkdir -p $C; cd $C
  python3 -c "
import numpy as np
z = dict(np.load('$B/jsc/nets/$n.npz')); z['ib'] = np.array(2); np.savez('$C/lad_tmp_${n}_$l.npz', **z)"; mv lad_tmp_${n}_$l.npz $z
  python $B/ladder/gen_ladder.py $z $D $l > $D.gen.log 2>&1 || { echo "lad $n $l: GENERATION FAILED"; return; }
  python $B/jsc/sim.py $z $D > $D.sim.log 2>&1 || { echo "lad $n $l: SIMULATION FAILED"; return; }
  $B/latency/synth_pw.sh $D/syn top clk $D/files.txt 5.0 > $D/syn.log 2>&1
  python3 -c "
import json;i=json.load(open('$D/info.json'));print('lad $n $l: in bits', i['in_bits'], 'latency', i['latency_cycles'], 'sim latency', i.get('sim_latency'), 'sim errors', i.get('sim_errors'), 'checked', i.get('sim_checked'), 'numpy', i.get('matches_numpy'), '$(res $D/syn)')"
}
job() { "$@" >> $C/run.log 2>&1; }
export -f res flow hgq core lad job
[ -n "$1" ] && { job "$@"; exit; }
echo "x56 start $(date "+%F %T")" >> $C/run.log
xargs -P 2 -L 1 $B/scratch/memgate.sh 15 bash -c 'job "$@"' _ <<R
core $B/ladder/x24/L_d1w8g_a4_s90/p5.0_c5.0_io jsc8_5 5.0
core $B/ladder/x24/u4g_a4_s90_i8/p5.0_c5.0_io jsc4_5 5.0
core $B/ladder/x24/d2w8_a4_s85_i8/p5.0_c5.0_io jscL_5 5.0
core $B/ladder/x24/L_d1w8g_a4_s90/p2.0_c2.0_io jsc8_2 2.0
core $H/x24/uh565_2.0 uh565_2 2.0
core $H/x24/ug853_2.0 ug853_2 2.0
flow N_h64_w2a2_s95 u2
flow N_h64_w4a3_s95 u2
lad N_h64_w2a2_s95 L3
lad N_h64_w2a2_s95 L4
lad N_h64_w4a3_s95 L3
lad N_h64_w4a3_s95 L4
core $C/flow_N_h64_w2a2_s95_u2 uns2_5 5.0
core $C/flow_N_h64_w4a3_s95_u2 uns4_5 5.0
flow u4_a5_s85_i8 b1
flow u4_a4_s85_i8 b1
flow d2w8_a4_s90_i8 b1
flow d2w6_a4_s90_i8 b1
flow u4_a5_s90_i8 b1
flow u4_a4_s90_i8 b1
flow d2w6_a4_s93_i8 b1
flow L_u4g_a5_s90 b1
flow u4_a4_s93_i8 b1
flow d1w8_a4_s90_i8 b1
flow L_u4g_a4_s88 b1
hgq f7516 5.0
hgq f7555 5.0
hgq h7596 5.0
hgq f7597 5.0
hgq f7620 5.0
core $C/flow_u4_a5_s85_i8_b1 u4a5_5 5.0
R
echo "x56 done $(date "+%F %T")" >> $C/run.log
