#!/bin/bash
# Place and route the fused MLP designs again with a power report (Vivado vectorless, routed).
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/power
one() {  # name top clk filelist period
  mkdir -p "$1/viv"; cd "$1/viv"
  vivado -mode batch -nojournal -log vivado.log -source /mnt/data6/finn_plus_work/power/synth_power.tcl -tclargs "$(readlink -f ..)" "$2" "$3" "$4" "$5" > /dev/null 2>&1
  echo "$1: exit $?" >> /mnt/data6/finn_plus_work/power/run.log
}
L=/mnt/data6/finn_plus_work/latency; H=/mnt/data6/finn_plus_work/hgq/hw
one unsw_fused_da_5ns top ap_clk $L/fused_cybsec_c5.0/files.txt 5.0 &
one unsw_fused_da_2ns top ap_clk $L/fused_cybsec_c2.0/files.txt 2.0 &
wait
one unsw_fused_synth_5ns top ap_clk $L/synfused_cybsec_trained/files.txt 5.0 &
one unsw_hgq_353 top clk $H/uh565_s8p2/files.txt 2.0 &
wait
one unsw_hgq_635 top clk $H/ug853_s8p2/files.txt 2.0
echo done >> /mnt/data6/finn_plus_work/power/run.log
