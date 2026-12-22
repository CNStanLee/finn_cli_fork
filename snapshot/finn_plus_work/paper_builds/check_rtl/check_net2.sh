#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# check_net2.sh (like check_net.sh, for builds whose stitched project was moved to output/stitched_ip) <build folder name> <reference .bin> <images> <cycles per frame>: RTL simulation of the stitched network of a finished ResNet-18 build with the first test images,
# compared word by word with the integer network in Python. The code folders come from the archive FINN_TMP.tar.zst and are removed afterwards.
set -euo pipefail
B=/mnt/data6/finn_plus_work/paper_builds; H=$B/check_rtl; N=$1; REF=$2; K=$3; P=$4; D=$B/$N; W=$H/sim_$N; L=$H/$N.txt
[[ "$N" =~ ^r18_[a-z0-9_]+$ ]] || { echo "unexpected build name $N"; exit 1; }
say() { echo "$(date '+%F %T') $*" | tee -a "$L"; }
: > "$L"; say "start $N, $K images, one every $P cycles"
LIST=$D/output/stitched_ip/all_verilog_srcs.txt; [ -s "$LIST" ] || { say "no source list"; exit 1; }
source /tools/Xilinx/Vivado/2022.2/settings64.sh
restored=0
cleanup() {
	cd "$H"; [ -d "$H/sim_$N" ] && rm -rf "$H/sim_$N"
	if [ $restored = 1 ] && [ -s "$D/FINN_TMP.tar.zst" ] && [ -d "$D/FINN_TMP" ]; then rm -rf "$D/FINN_TMP"; fi
}
trap cleanup EXIT
if [ ! -d "$D/FINN_TMP" ]; then
	# only the sources of the stitched design, the headers and the data files of weights, thresholds and HLS tables
	tar -I zstd -tf "$D/FINN_TMP.tar.zst" > "$H/$N.members"
	{ tr ' ' '\n' < "$LIST" | grep -o "FINN_TMP/.*" || true; grep -E '\.(dat|mem|vh|svh)$' "$H/$N.members" | grep -vE '/(\.autopilot|syn|sim|simulation_[a-z]*)/' || true; } | sort -u > "$H/$N.want"
	sort "$H/$N.members" | comm -12 - "$H/$N.want" > "$H/$N.list"; restored=1
	tar -I zstd -xf "$D/FINN_TMP.tar.zst" -C "$D" -T "$H/$N.list"; say "restored $(wc -l < "$H/$N.list") files, $(du -sh "$D/FINN_TMP" | cut -f1)"; rm -f "$H/$N.members" "$H/$N.want" "$H/$N.list"
fi
mkdir -p "$W"; cd "$W"
/home/changhong/anaconda3/bin/python -I "$H/stim.py" "$REF" "$K" "$W/in.mem" "$W/ref.mem" >> "$L"
tr ' ' '\n' < "$LIST" | grep . > srcs.txt
# older builds moved the stitched project (and for some the generated sources) to output/stitched_ip
map_src() { while read -r f; do if [ -e "$f" ]; then echo "$f"; continue; fi; r=${f#$D/FINN_TMP/}; g=$D/output/stitched_ip/${r#*/}; h=$D/output/stitched_ip/ip/src/${f##*/}; if [ -e "$g" ]; then echo "$g"; elif [ -e "$h" ]; then echo "$h"; else echo "$f"; fi; done; }
map_src < srcs.txt > srcs2.txt; mv srcs2.txt srcs.txt; say "$(grep -c output/stitched_ip srcs.txt || true) sources from the output folder, $(while read -r f; do [ -e "$f" ] || echo x; done < srcs.txt | wc -l) missing"
# HLS modules read their constant tables from the simulation folder (./<name>.dat)
find "$D/FINN_TMP" -path '*/hdl/verilog/*.dat' -exec cp {} . ';'
say "$(find . -maxdepth 1 -name '*.dat' | wc -l) constant tables of HLS modules"
inc=$(grep -E '\.s?vh$' srcs.txt | xargs -r -n1 dirname | sort -u | sed 's/^/--include /' | tr '\n' ' ')
{
	echo "verilog work $XILINX_VIVADO/data/verilog/src/glbl.v"
	{ grep -E '_pkg\.sv$' srcs.txt || true; } | sed "s#^#sv work $inc#"
	{ grep -vE '_pkg\.sv$|\.s?vh$' srcs.txt || true; } | awk -v i="$inc" '/\.sv$/ {print "sv work " i $0; next} /\.v$/ {print "verilog work " i $0; next} /\.vhdl?$/ {print "vhdl work " $0; next} {print "unknown " $0 > "/dev/stderr"; exit 1}'
	echo "sv work $H/tb_net.sv"
} > sim.prj
xvlog --relax -prj sim.prj > xvlog.log 2>&1 || { tail -5 xvlog.log | tee -a "$L"; exit 1; }
say "xvlog done"
xelab work.tb_net work.glbl --relax --O3 --mt 4 -s tbsim -timescale 1ns/1ps -generic_top "IN_FILE=\"$W/in.mem\"" -generic_top "OUT_FILE=\"$W/out.txt\"" -generic_top "N_IN=$((3072 * K))" -generic_top "FRAME_PERIOD=$P" \
	-L unisims_ver -L unimacro_ver -L secureip -L xpm -L floating_point_v7_1_15 > xelab.log 2>&1 || { tail -5 xelab.log | tee -a "$L"; exit 1; }
say "xelab done"
set +o pipefail; xsim tbsim -R -nolog 2>&1 | grep --line-buffered -E '^(Error|Warning|WARNING|ERROR|TB_NET)|annot (open|be opened)|not (be )?(opened|found)' | head -c 50000000 > xsim_out.log; set -o pipefail
{ grep -E "TB_NET (DONE|UNKNOWN|TIMEOUT)" xsim_out.log || true; } | tee -a "$L"
say "xsim done, errors $(grep -ciE '^error' xsim_out.log || true), warnings $(grep -ciE '^warning|opened|not found' xsim_out.log || true)"
{ grep -viE '^TB_NET' xsim_out.log || true; } | cut -c1-160 | sort | uniq -c | sort -rn | head -5 | tee -a "$L" || true
cp out.txt "$H/$N.out.txt"; /home/changhong/anaconda3/bin/python -I "$H/compare.py" out.txt ref.mem | tee -a "$L"
say end
