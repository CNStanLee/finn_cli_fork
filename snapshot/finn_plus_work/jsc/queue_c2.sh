#!/bin/bash
# 2026-12-08: place and route at a 2.0 ns target (for the HiPEAC paper, Table I / Fig. 2):
#  - the five JSC designs of this work with deep pipelines (hw/*_dac2, alkaid cutoff 1.7),
#  - the four HGQ + da4ml JSC designs of Table IV with the same rule (hgq/hw/*_c2),
#  - the archived fully unrolled FINN UNSW-NB15 design, for its power (baselines/finn_unrolled_unsw_power).
# Three Vivado runs at a time on cores 6-17. Results: syn/*/{util.rpt,wns.txt,power.rpt}.
J=/mnt/data6/finn_plus_work/jsc
H=/mnt/data6/finn_plus_work/hgq
T=/mnt/data6/finn_plus_work/ablation/timing/unsw-nm
SY=/mnt/data6/finn_plus_work/latency/synth_pw.sh
echo "start $(date '+%F %T')"
jobs=()
for n in L_d1w8g_a4_s90 u4_a4_s93_i8 u4_a4_s90_i8 u4_a4_s85_i8 u4_a5_s85_i8; do jobs+=("$J/syn/${n}_dac2|$J/hw/${n}_dac2/files.txt|top|clk"); done
for n in f7476 f7555 f7597 f7620; do jobs+=("$H/hw/${n}_c2_syn|$H/hw/${n}_c2/files.txt|top|clk"); done
jobs+=("/mnt/data6/finn_plus_work/baselines/finn_unrolled_unsw_power/syn|/mnt/data6/finn_plus_work/baselines/finn_unrolled_unsw_power/files.txt|finn_design_wrapper|ap_clk")
i=0
for j in "${jobs[@]}"; do
  IFS='|' read -r out fl top clk <<< "$j"
  $SY "$out" "$top" "$clk" "$fl" 2.0 &
  i=$((i+1)); if [ $((i % 3)) -eq 0 ]; then wait; fi
done
wait
echo "done $(date '+%F %T')"
