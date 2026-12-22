#!/bin/bash
# run_stitched_sim.sh <source list file> <in.mem> <work dir> <result file> [passes]
# xsim simulation of a RadioML stitched IP with tb_stitched.sv (RTL sources or the funcsim netlist). Run it through
# scripts/job.sh. The work directory is deleted afterwards unless KEEP_SIM=1. XMON=<file.sv>: an extra top-level
# module (e.g. a monitor that reports the first unknown value on every stream of the design). PERIOD=<cycles>: paced
# input (tb_stitched FRAME_PERIOD), MAXCYC=<cycles>: stop there.
set -euo pipefail
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LIST=$1; IN=$2; W=$3; RES=$4; PASSES=${5:-2}
source /tools/Xilinx/Vivado/2022.2/settings64.sh
rm -rf "$W"; mkdir -p "$W"; cd "$W"
inc=""
for f in $(cat "$LIST"); do case $f in *.vh|*.svh) inc="$inc --include $(dirname "$f")";; esac; done
{
	grep -q "module glbl" $(grep -E '\.v$' "$LIST" | head -1) 2>/dev/null || echo "verilog work $XILINX_VIVADO/data/verilog/src/glbl.v"
	for f in $(grep -E '_pkg\.sv$' "$LIST"); do echo "sv work $inc $f"; done
	for f in $(cat "$LIST"); do
		case $f in
		*_pkg.sv) ;;
		*.vh|*.svh) ;;
		*.sv) echo "sv work $inc $f";;
		*.v)  echo "verilog work $inc $f";;
		*) echo "unknown source $f" >&2; exit 1;;
		esac
	done
	echo "sv work $H/tb_stitched.sv"
	[ -z "${XMON:-}" ] || echo "sv work $XMON"
} > sim.prj
N=$(grep -c . "$IN")
date '+%F %T start'
xvlog --relax -prj sim.prj > xvlog.log 2>&1 || { tail -20 xvlog.log; exit 1; }
date '+%F %T xvlog done'
xelab work.tb_stitched work.glbl ${XMON:+work.xmon} --relax --O3 --mt 8 -s tbsim -timescale 1ns/1ps \
	-generic_top "IN_FILE=\"$IN\"" -generic_top "OUT_FILE=\"$W/out.txt\"" -generic_top "N_IN=$N" -generic_top "PASSES=$PASSES" ${MAXCYC:+-generic_top "MAX_CYCLES=$MAXCYC"} ${PERIOD:+-generic_top "FRAME_PERIOD=$PERIOD"} \
	-L unisims_ver -L unimacro_ver -L secureip -L xpm -L floating_point_v7_1_15 > xelab.log 2>&1 || { tail -20 xelab.log; exit 1; }
date '+%F %T xelab done'
set +o pipefail; xsim tbsim -R -nolog 2>&1 | head -c 100000000 > xsim_out.log; set -o pipefail
date '+%F %T xsim done'
grep -E "TB_STITCHED|XMON" xsim_out.log
# assertion messages of the design (e.g. FINN's "Overflowing output queue"), counted by kind
echo "SIM_MESSAGES errors=$(grep -c '^Error:' xsim_out.log) warnings=$(grep -c '^Warning:' xsim_out.log)"
grep -E '^(Error|Warning):' xsim_out.log | sed -E 's/\\tb_stitched\([^)]*\) //; s/_[0-9]+([._ ])/_N\1/g' | sort | uniq -c | sort -rn | head -20 || true
{ cat out.txt; echo "SIM_MESSAGES errors=$(grep -c '^Error:' xsim_out.log) warnings=$(grep -c '^Warning:' xsim_out.log)"; } > "$RES"
cd /; [ "${KEEP_SIM:-0}" = 1 ] || rm -rf "$W"
