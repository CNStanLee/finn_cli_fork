# X29, part 4: the changed memstream.sv (distributed RAM rounded up to a power of two) next to the old one
# usage: vivado -mode batch -source memcheck.tcl -tclargs <out file> <part> <old rtllib> <new rtllib>
lassign $argv out part old new
set_param general.maxThreads 2
proc used {name} {
	set s [report_utilization -return_string]
	if {[regexp "\\| +$name\\*? +\\| +(\[0-9.\]+)" $s -> v]} { return $v }
	return 0
}
foreach {d w} {24 961 24 3073 12 6145 20 257 48 513 55 257 96 129 103 65 40 129} { foreach {tag lib style} [list old-auto $old auto new-dist $new distributed] {
	read_verilog -sv $lib/memstream/hdl/memstream.sv
	set f [open clk.xdc w]; puts $f "create_clock -name clk -period 2.0 \[get_ports clk\]"; close $f
	read_xdc -mode out_of_context clk.xdc
	if {[catch { synth_design -top memstream -part $part -mode out_of_context -generic SETS=1 -generic DEPTH=$d -generic WIDTH=$w -generic RAM_STYLE=$style } e]} {
		set r "$d $w $tag failed $e"
	} else {
		opt_design
		set r "$d $w $tag LUT [used {CLB LUTs}] LUTRAM [used {  LUT as Distributed RAM}] B36 [used {  RAMB36/FIFO}] B18 [used {  RAMB18}] WNS [get_property SLACK [get_timing_paths -max_paths 1 -setup]]"
	}
	set f [open $out a]; puts $f $r; close $f
	close_project
} }
