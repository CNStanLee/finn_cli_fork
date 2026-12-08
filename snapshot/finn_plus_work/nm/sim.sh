#!/bin/bash
# usage: sim.sh <config dir>   -- behavioural simulation of one prototype configuration
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd "$1" || exit 2
mkdir -p sim && cd sim || exit 2
xvlog -sv /mnt/data6/finn_plus_work/nm/rtl/mvu_nm.sv ../top.sv ../tb.sv > xvlog.log 2>&1 || { tail -5 xvlog.log; exit 1; }
xelab tb -s tb_sim -timescale 1ns/1ps > xelab.log 2>&1 || { tail -5 xelab.log; exit 1; }
xsim tb_sim -R > xsim.log 2>&1
grep -E "TB PASS|TB FAIL|MISMATCH|TIMEOUT|ERROR" xsim.log | head -8
