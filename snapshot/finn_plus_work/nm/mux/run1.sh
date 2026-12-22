#!/bin/bash
# run1.sh <dir>: simulate the design of mux_exp.py and place it out of context as FINN does (synth, opt, place, route at 5 ns)
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
d=$(readlink -f "$1"); cd "$d" || exit 2; mkdir -p sim viv; s=$(date +%s)
( cd sim && xvlog -sv --relax $(cat ../files.txt) ../tb.sv > xvlog.log 2>&1 && xelab --relax -timescale 1ns/1ps tb -s tb > xelab.log 2>&1 && xsim tb -R > xsim.log 2>&1 )
r=$(grep -h "TB \|interval" sim/xsim.log 2>/dev/null | tr '\n' ' ')
cat > viv/run.tcl <<T
foreach f [split [read [open $d/files.txt]]] { if {\$f ne ""} { read_verilog -sv \$f } }
set x [open $d/viv/clk.xdc w]; puts \$x "create_clock -name ap_clk -period 5.0 \[get_ports ap_clk\]"; close \$x
read_xdc -mode out_of_context $d/viv/clk.xdc
synth_design -top top -part xczu7ev-ffvc1156-2-e -mode out_of_context
opt_design; place_design; route_design
report_utilization -file $d/util.rpt; report_utilization -hierarchical -file $d/hier.rpt; report_timing_summary -file $d/timing.rpt
set o [open $d/wns.txt w]; puts \$o [get_property SLACK [get_timing_paths -max_paths 1 -setup]]; close \$o
T
( cd viv && vivado -mode batch -nojournal -log vivado.log -source run.tcl > /dev/null 2>&1 )
python3 - "$d" "$r" $(( $(date +%s) - s )) <<'P'
import re,sys,json,os
d,r,t=sys.argv[1:4]; c=json.load(open(d+"/config.json")); u=open(d+"/util.rpt").read() if os.path.exists(d+"/util.rpt") else ""
g=lambda n:(lambda m: float(m.group(1)) if m else 0)(re.search(r"\|\s*"+re.escape(n)+r"\s*\|\s*([\d.]+)\s*\|",u))
c.update(name=os.path.basename(d),LUT=int(g("CLB LUTs")),LOGIC=int(g("LUT as Logic")),LUTRAM=int(g("LUT as Distributed RAM")),SRL=int(g("LUT as Shift Register")),FF=int(g("CLB Registers")),B18=int(2*g("RAMB36/FIFO*")+g("RAMB18")),DSP=int(g("DSPs")),fmax=round(1000/(5-float(open(d+"/wns.txt").read()))) if os.path.exists(d+"/wns.txt") else 0,tb=r.strip(),s=int(t))
json.dump(c,open(d+"/result.json","w")); print(json.dumps(c))
P
rm -rf "$d/viv/.Xil"
