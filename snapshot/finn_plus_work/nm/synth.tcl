# usage: vivado -mode batch -source synth.tcl -tclargs <config dir>
set dir [lindex $argv 0]
read_verilog -sv /mnt/data6/finn_plus_work/nm/rtl/mvu_nm.sv
read_verilog -sv $dir/top.sv
set xdc $dir/clk.xdc
set f [open $xdc w]
puts $f "create_clock -name clk -period 5.0 \[get_ports clk\]"
close $f
read_xdc -mode out_of_context $xdc
synth_design -top top -part xczu7ev-ffvc1156-2-e -mode out_of_context
opt_design
place_design
route_design
report_utilization -file $dir/util.rpt
report_timing_summary -file $dir/timing.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set f [open $dir/wns.txt w]
puts $f $wns
close $f
