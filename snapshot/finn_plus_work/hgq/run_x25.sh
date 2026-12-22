#!/bin/bash
# X25 (2026-12-17), from run_x24.sh, tree run/x25-compare; fourth column: delay budget per stage. Unit x9-hgq25.
# X20 (2026-12-16): the per-weight (HGQ) models through the build flow: finn.util.hgq_import, stitched IP with RTL check on 20 test vectors,
# place and route at 2 ns and 5 ns, latency; until now they came from the script hgq_hw2.py. Tree run/x24-merge (X24).
# first run void (no target_fps in the configuration): x20/void_run.log. With an argument "only CKPT DATA CLK" one build.
# usage: systemd-run --user --unit=x9-hgqflow --collect -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file> [after <unit>]
[ "$1" = after ] && while systemctl --user is-active -q $2.service; do sleep 20; done
B=/mnt/data6/finn_plus_work; H=$B/hgq; set +u; source $B/env.sh >/dev/null 2>&1
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="$PATH:/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin"
T=$B/worktrees/x25; export PYTHONPATH=$T/src:$T:$T/finn_xsi B H
one() {  # checkpoint, jsc|unsw, clock
  n=$1; clk=$3; export DA_CUT=$4; D=$H/x25/${n}_$clk${4:+_c$4}; mkdir -p $D; cd $D || return
  python $H/x25_convert.py $H/picks/$n.keras $D $2 $clk > convert.log 2>&1 || { echo "$n $clk: CONVERT FAILED $(tail -1 convert.log | cut -c1-200)"; return; }
  grep -q " 0 mismatches" convert.log || { echo "$n $clk: CONVERT MISMATCH $(tail -1 convert.log)"; return; }
  cat > build.yaml <<Y
fpga_part: xczu7ev-ffvc1156-2-e
synth_clk_period_ns: $clk
target_fps: 200000000
mvau_wwidth_max: 100000
standalone_thresholds: true
auto_fifo_strategy: force_minimal_fifos
save_intermediate_models: true
output_dir: out
verify_steps: [stitched_ip_rtlsim]
verify_input_npy: input.npy
verify_expected_output_npy: expected_output.npy
generate_outputs: [estimate_reports, stitched_ip]
steps: [step_create_dataflow_partition, step_apply_folding_config, step_generate_estimate_reports, step_generate_hardware, step_create_stitched_ip]
Y
  s=$(date +%s); finn build build.yaml model.onnx -b $D/tmp -n 2 -s --batch > log.txt 2>&1; rc=$?; t=$(( $(date +%s) - s ))
  [ -f out/stitched_ip/all_verilog_srcs.txt ] || { echo "$n $clk: BUILD FAILED rc $rc"; return; }
  $B/latency/synth_pw.sh syn finn_design_wrapper ap_clk out/stitched_ip/all_verilog_srcs.txt $clk > syn.log 2>&1
  python3 $B/latency/tb_latency.py out 1 1 > lat.txt 2>&1
  l=$(grep -E "^\| (CLB|Slice) LUTs" syn/util.rpt | head -1 | awk -F"|" '{print $3}' | tr -d " ")
  echo "$n $clk ${4:+budget $4}: $(tail -1 convert.log); build rc $rc ${t}s; LUT $l WNS $(cat syn/wns.txt 2>/dev/null); check $(ls out/verification_output 2>/dev/null | grep -c SUCCESS) ok $(ls out/verification_output 2>/dev/null | grep -c FAIL) fail; $(head -1 lat.txt)"
}
export -f one
[ "$1" = only ] && { one $2 $3 $4; exit; }
echo "x25 start $(date "+%F %T")" >> $H/x25/run.log
xargs -P 1 -L 1 $B/scratch/memgate.sh 15 bash -c 'one "$@"' _ >> $H/x25/run.log 2>&1 <<'R'
uh565 unsw 2.0
f7597 jsc 2.0 2.1
f7620 jsc 2.0 2.1
f7597 jsc 5.0
f7620 jsc 5.0
uc495 unsw 5.0
ug649 unsw 5.0
uh565 unsw 5.0
R
echo "x25 done $(date "+%F %T")" >> $H/x25/run.log
