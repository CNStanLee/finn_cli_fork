# X29, part 3: one fused ResNet-18 layer (576 x 64, 3 bit) alone. Is the LUT count above alkaid's cost (21,920) a matter of the synthesis settings?
# usage: vivado -mode batch -source fusedsyn.tcl -tclargs <out file> <folder with the Verilog> <top> <part>
lassign $argv out src top part
set_param general.maxThreads 4
proc used {name} {
	set s [report_utilization -return_string]
	if {[regexp "\\| +$name\\*? +\\| +(\[0-9.\]+)" $s -> v]} { return $v }
	return 0
}
foreach {tag clk opts} {
	noclk  0   {}
	clk5   5.0 {}
	area   5.0 {-directive AreaOptimized_high}
	area0  0   {-directive AreaOptimized_high}
	full   5.0 {-flatten_hierarchy full}
	perf   5.0 {-directive PerformanceOptimized}
} {
	read_verilog [glob $src/*da_core*.v]
	if {$clk > 0} {
		set f [open clk.xdc w]; puts $f "create_clock -name clk -period $clk \[get_ports clk\]"; close $f
		read_xdc -mode out_of_context clk.xdc
	}
	if {[catch { synth_design -top $top -part $part -mode out_of_context {*}$opts } e]} {
		set r "$tag failed $e"
	} else {
		set a [used {CLB LUTs}]; opt_design
		set r "$tag synth LUT $a opt LUT [used {CLB LUTs}] CARRY8 [used {CARRY8}] FF [used {CLB Registers}]"
		if {$tag in {clk5 area}} {
			place_design; route_design
			append r " routed LUT [used {CLB LUTs}] WNS [get_property SLACK [get_timing_paths -max_paths 1 -setup]]"
		}
	}
	set f [open $out a]; puts $f $r; close $f
	close_project
}
