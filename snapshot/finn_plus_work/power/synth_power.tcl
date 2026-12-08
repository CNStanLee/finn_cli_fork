# usage: vivado -mode batch -source synth.tcl -tclargs <out dir> <top> <clock port> <file list>
lassign $argv dir top clk flist period
if {$period eq ""} { set period 5.0 }
set f [open $flist r]
foreach s [split [read $f] "\n"] {
	if {$s eq ""} continue
	if {[string match *.vh $s] || [string match *.svh $s]} continue
	if {[string match *.sv $s]} { read_verilog -sv $s } else { read_verilog $s }
}
close $f
set xdc $dir/clk.xdc
set f [open $xdc w]
puts $f "create_clock -name clk -period $period \[get_ports $clk\]"
close $f
read_xdc -mode out_of_context $xdc
synth_design -top $top -part xczu7ev-ffvc1156-2-e -mode out_of_context
opt_design
place_design
route_design
report_utilization -file $dir/util.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $dir/util_hier.rpt
report_timing_summary -file $dir/timing.rpt
report_power -file $dir/power.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set f [open $dir/wns.txt w]
puts $f $wns
close $f
set f [open $dir/period.txt w]
puts $f $period
close $f
