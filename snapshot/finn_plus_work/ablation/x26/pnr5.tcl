# X26: latency/synth_pw.tcl with several placer directives on one synthesis: vivado -source pnr5.tcl -tclargs OUTDIR TOP CLOCK FILELIST PERIOD DIRECTIVE...
set dirs [lassign $argv dir top clk flist period]
set_param general.maxThreads 4
set f [open $flist r]
foreach s [split [read $f] "\n"] {
	if {$s eq ""} continue
	if {[string match *.vh $s] || [string match *.svh $s]} continue
	if {[string match *.sv $s]} { read_verilog -sv $s } else { read_verilog $s }
}
close $f
set f [open $dir/clk.xdc w]; puts $f "create_clock -name clk -period $period \[get_ports $clk\]"; close $f
read_xdc -mode out_of_context $dir/clk.xdc
synth_design -top $top -part xczu7ev-ffvc1156-2-e -mode out_of_context
opt_design
write_checkpoint -force $dir/opt.dcp
close_project
foreach d $dirs {
	open_checkpoint $dir/opt.dcp
	place_design -directive $d
	route_design
	report_utilization -file $dir/util_$d.rpt
	report_timing_summary -file $dir/timing_$d.rpt
	set f [open $dir/res.txt a]; puts $f "$d WNS [get_property SLACK [get_timing_paths -max_paths 1 -setup]] WHS [get_property SLACK [get_timing_paths -max_paths 1 -hold]]"; close $f
	close_project
}
