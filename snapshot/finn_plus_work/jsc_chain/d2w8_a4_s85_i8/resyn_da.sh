#!/bin/bash
# rerun of place and route + latency of the DA chain (the first try was OOM-killed at 10 GB in technology mapping)
cd /mnt/data6/finn_plus_work/jsc_chain/d2w8_a4_s85_i8
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn_da finn_design_wrapper ap_clk out_da/stitched_ip/all_verilog_srcs.txt 5.0
python3 /mnt/data6/finn_plus_work/latency/tb_latency.py out_da 1 1 > lat_da.txt 2>&1
echo "d2w8_a4_s85_i8 da (resyn 16G): WNS $(cat syn_da/wns.txt 2>/dev/null), $(head -1 lat_da.txt)" >> ../queue.log
