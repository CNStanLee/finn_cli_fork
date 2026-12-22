#!/bin/bash
# X26 (2026-12-17): how safe is the 2 ns clock of the five flow designs of ladder/x24 (d2w8 had 0.03 ns left)? One synthesis, five placer directives each
# (Vivado has no placement seed), same steps as latency/synth_pw.tcl. The Verilog is the same on run/x25-compare.
# usage: systemd-run --user --unit=x9-seeds --collect -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh >/dev/null 2>&1; cd $B/ablation/x26 || exit 2
echo "start $(date "+%F %T")" >> run.log
for n in d2w8_a4_s85_i8 u4g_a4_s90_i8 N_h64_w4a3_s95 N_h64_w2a2_s95 L_d1w8g_a4_s90; do for v in io nf; do
  s=$B/ladder/x24/$n/p2.0_c2.0_$v; o=$PWD/${n}_$v; mkdir -p $o; $B/scratch/memgate.sh 12 true
  python3 unpack.py $s/tmp || { echo "$n $v: unpacking failed" >> run.log; continue; }
  t=$(date +%s); (cd $o && vivado -mode batch -nojournal -log vivado.log -source ../pnr5.tcl -tclargs $o finn_design_wrapper ap_clk $s/out/stitched_ip/all_verilog_srcs.txt 2.0 Default Explore ExtraNetDelay_high AltSpreadLogic_high EarlyBlockPlacement > /dev/null 2>&1); rc=$?
  python3 unpack.py -d $s/tmp >> run.log 2>&1
  echo "$n $v: rc $rc $(( $(date +%s) - t ))s $(tr '\n' ';' < $o/res.txt)" >> run.log
done; done
echo "done $(date "+%F %T")" >> run.log
