#!/bin/bash
# Six out-of-context implementations, two at a time.
cd /mnt/data6/finn_plus_work/latency
run() { ./synth.sh "$@" >> synth_all.log 2>&1; }
for m in jsc_w4w2a2 jsc_w4a4; do
  ( run synth_${m}_ufifo finn_design_wrapper ap_clk out_${m}_ufifo/stitched_ip/all_verilog_srcs.txt
    run synth_${m}_fused top ap_clk fused_${m}/files.txt ) &
  run synth_${m}_unofifo finn_design_wrapper ap_clk out_${m}_unofifo/stitched_ip/all_verilog_srcs.txt
  wait
done
echo done > synth_all.done
