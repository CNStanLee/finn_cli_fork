# X32 (2026-12-17): what does a comparison with a constant cost, written as alkaid's shift_adder with only its top bit used, and as a comparison?
# usage: vivado -mode batch -source cmpsyn.tcl -tclargs <out file> <shift_adder.v> <part>
lassign $argv out sa part
set_param general.maxThreads 2
proc used {name} {
	set s [report_utilization -return_string]
	if {[regexp "\\| +$name\\*? +\\| +(\[0-9.\]+)" $s -> v]} { return $v }
	return 0
}
# 64 values of W bits, 7 thresholds each, every comparison registered
proc source_text {w style} {
	set n 64; set k 7
	set t "module top(input clk, input \[[expr {$n*$w-1}]:0\] d, output reg \[[expr {$n*$k-1}]:0\] q);\n reg \[[expr {$n*$w-1}]:0\] r; wire \[[expr {$n*$k-1}]:0\] c;\n always @(posedge clk) begin r <= d; q <= c; end\n"
	expr {srand(7)}
	for {set i 0} {$i < $n} {incr i} {
		for {set j 0} {$j < $k} {incr j} {
			set v [expr {1 + int(rand() * ((1 << ($w-2)) - 1))}]
			set x "r\[[expr {$i*$w+$w-1}]:[expr {$i*$w}]\]"
			set id [expr {$i*$k+$j}]
			if {$style eq "adder"} {
				append t " wire \[[expr {$w-1}]:0\] s$id; FusedLayers_rtl_0_da_core_shift_adder #($w,[expr {$w-2}],1,0,$w,0,0,1) a$id ($x,[expr {$w-2}]'d$v,s$id); assign c\[$id\] = s$id\[[expr {$w-1}]\];\n"
			} else {
				append t " assign c\[$id\] = \$signed($x) < \$signed($w'd$v);\n"
			}
		}
	}
	append t "endmodule\n"
	return $t
}
foreach w {6 7 8 9 10 11 12 14} { foreach style {adder compare} { foreach period {5.0 2.0} {
	set f [open top.v w]; puts $f [source_text $w $style]; close $f
	set f [open clk.xdc w]; puts $f "create_clock -name clk -period $period \[get_ports clk\]"; close $f
	read_verilog [list top.v $sa]; read_xdc -mode out_of_context clk.xdc
	if {[catch { synth_design -top top -part $part -mode out_of_context; opt_design } e]} { set r "$w $style $period failed $e" } else {
		set l [used {CLB LUTs}]
		set r "$w $style $period LUT $l per comparison [format %.2f [expr {$l / 448.0}]] CARRY8 [used {CARRY8}] WNS [get_property SLACK [get_timing_paths -max_paths 1 -setup]]"
	}
	set f [open $out a]; puts $f $r; close $f
	close_project
} } }
