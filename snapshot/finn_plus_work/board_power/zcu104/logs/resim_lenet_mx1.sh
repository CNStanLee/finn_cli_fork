#!/bin/bash
# Copyright (C) 2026, Changhong Li
# the sim step of lenet_mx1 with a longer active phase (the watchdog of tb_harness.sv has no term for the flush of a slow
# design, 6 x 3 x 163314 cycles), both long scenarios in parallel, then the remaining steps of the chain
set -uo pipefail
cd /mnt/data6/finn_plus_work/board_power/zcu104; D=lenet_mx1; B=$PWD/build/$D; E=$PWD/$D/evidence
SIM_TAG=_real ONLY=real bash harness/sim/run_sim_tag.sh $D "$E" > "$B/sim_real.out" 2>&1 &
SIM_TAG=_rest ONLY="neg stream restart restart_neg clkgen" bash harness/sim/run_sim_tag.sh $D "$E" > "$B/sim_rest.out" 2>&1 &
wait
cat "$B/sim_real.out" "$B/sim_rest.out" > "$B/sim.out"; cat "$B/sim.out"
if grep -qE "FAIL|tool failure|no RESULT" "$B/sim.out" || ! grep -q "scenario=real .*PASS" "$B/sim.out" || ! grep -q "scenario=neg .*PASS" "$B/sim.out"; then echo "##### $D resim FAILED $(date '+%F %T')"; exit 1; fi
python3 scripts/gen_cfg.py $D "$B/cfg_sum" > /dev/null; source "$B/cfg_sum/cfg.sh"; source /tools/Xilinx/Vivado/2022.2/settings64.sh
{
	echo "xsim simulations of the board-power harness, design $D, $(date '+%F %T'), $(xsim --version 2>/dev/null | head -1)"
	echo "DUT clock in the clkgen / postroute scenarios: $CFG_FCLK_KHZ kHz"
	echo "negative test (neg): expected beat $((CFG_N_OUT / 2)) of $CFG_N_OUT, $(grep -o 'bit [0-9]* flipped' "$B/sim_rest.out" | head -1) in a copy of $(basename "$CFG_EXP_MEM")"
	echo "sources:"
	sha256sum harness/*.sv harness/sim/*.sv "$CFG_IN_MEM" "$CFG_EXP_MEM" $(for f in $CFG_DUT_FILES; do case $f in "$PWD"/*) echo "$f";; esac; done) | sed "s|$PWD/||; s/^/  /"
	echo "results:"
	grep -h "^RESULT" "$E"/sim_*.log | sed 's/^/  /'
} > "$E/sim_summary.txt"
date '+%F %T' > "$B/stamps/sim"
bash scripts/all.sh $D >> logs/chain_$D.log 2>&1; tail -n 2 logs/chain_$D.log
