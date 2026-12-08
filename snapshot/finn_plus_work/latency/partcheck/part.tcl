foreach p {xcu55c-fsvh2892-2L-e xczu7ev-ffvc1156-2-e xcu250-figd2104-2L-e xc7z020clg400-1} {
	set parts [get_parts -quiet $p]
	if {[llength $parts] == 0} { puts "PART $p : not installed"; continue }
	set s "PART $p :"
	foreach k {LUT_ELEMENTS FLIPFLOPS BLOCK_RAMS DSP ULTRA_RAMS SLICES} {
		if {[lsearch [list_property $parts] $k] >= 0} { append s " $k=[get_property $k $parts]" }
	}
	puts $s
}
# licence check: synthesise a trivial module for the U55C part
set f [open t.v w]
puts $f "module t(input clk, input \[7:0\] a, output reg \[7:0\] q); always @(posedge clk) q <= a + 8'd3; endmodule"
close $f
read_verilog t.v
if {[catch {synth_design -top t -part xcu55c-fsvh2892-2L-e -mode out_of_context} msg]} { puts "U55C_SYNTH failed: $msg" } else {
	if {[catch {opt_design; place_design; route_design} msg]} { puts "U55C_IMPL failed: $msg" } else { puts "U55C_IMPL ok" }
}
