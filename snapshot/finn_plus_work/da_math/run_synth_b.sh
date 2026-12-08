#!/bin/bash
# B in Vivado: generate the five designs, then implement them out of context one at a time
# (xczu7ev, 5 ns, as the earlier fused calibration in ../latency).
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/finn_plus_work/worktrees/hgq-import/src:/mnt/data6/finn_plus_work/da_math
export TMPDIR=/mnt/data6/finn_plus_work/da_math/out/synth_B/tmp
mkdir -p "$TMPDIR"
cd /mnt/data6/finn_plus_work/da_math/out/synth_B
gen() { echo "=== gen $* $(date +%T)"; systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python ../../synth_b.py "$@" > "gen_$(basename "$3").log" 2>&1; echo "exit $?"; }
gen layer0 off L0_off
gen layer0 default L0_default
gen layer0 shared4 L0_shared4
gen fused on fused_on
gen fused off fused_off
for d in L0_off L0_default L0_shared4 fused_on fused_off; do
  echo "=== synth $d $(date +%T)"
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 3600 /mnt/data6/finn_plus_work/latency/synth.sh syn_$d top ap_clk $d/files.txt 5.0
done
echo "=== done $(date +%T)"
