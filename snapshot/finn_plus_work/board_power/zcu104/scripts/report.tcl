# Copyright (C) 2026, Changhong Li
#
# Reports and products of a finished implementation of the board-power harness.
# Sourced at the end of build.tcl; alone:  vivado -mode batch -source scripts/report.tcl -tclargs <design>
# (opens build/<design>/vivado; the strategy recorded in result.txt is then read from the run).
if {![info exists ROOT]} {
	set ROOT   [file dirname [file dirname [file normalize [info script]]]]
	set design [lindex $argv 0]
	set B $ROOT/build/$design
	source $B/cfg.tcl
	set proj $B/vivado
	set OUT  $B/out
	set RPT  $B/reports
	file mkdir $OUT $RPT
	open_project $proj/pwr_$design.xpr
	set strat [expr {[get_property strategy [get_runs impl_1]] eq "Performance_ExplorePostRoutePhysOpt" ? "explore" : "default"}]
}
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { puts "ERROR: impl_1 is not complete"; exit 1 }
open_run impl_1
set tag "$design, DUT clock $CFG(fclk_khz) kHz, MMCM $CFG(mmcm), implementation '$strat'"
report_timing_summary -delay_type min_max -max_paths 10 -report_unconstrained -file $RPT/timing_summary.rpt
report_timing -setup -max_paths 5 -nworst 1 -file $RPT/timing_worst_setup.rpt
report_utilization -file $RPT/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $RPT/utilization_hier.rpt
report_utilization -cells [get_cells $CFG(dut_inst)] -file $RPT/utilization_dut.rpt
report_power -file $RPT/power_estimate.rpt
report_power -hierarchical_depth 3 -file $RPT/power_estimate_hier.rpt
report_clocks -file $RPT/clocks.rpt
report_clock_utilization -file $RPT/clock_utilization.rpt
report_cdc -details -file $RPT/cdc.rpt
report_methodology -file $RPT/methodology.rpt
check_timing -verbose -file $RPT/check_timing.rpt
report_drc -file $RPT/drc.rpt
report_exceptions -file $RPT/timing_exceptions.rpt

# the numbers of the "Design Timing Summary" table: the line after the dashes below the header
set ts [report_timing_summary -return_string -no_detailed_paths]
set wns ""; set tns ""; set whs ""; set wpws ""
set lines [split $ts "\n"]
for {set i 0} {$i < [llength $lines]} {incr i} {
	if {[string first "WNS(ns)" [lindex $lines $i]] >= 0 && [string first "WPWS(ns)" [lindex $lines $i]] >= 0} {
		set v [regexp -all -inline {\S+} [lindex $lines [expr {$i + 2}]]]
		set wns [lindex $v 0]; set tns [lindex $v 1]; set whs [lindex $v 4]; set wpws [lindex $v 8]
		break
	}
}
set met [expr {[string first "All user specified timing constraints are met" $ts] >= 0}]
if {$wns eq "" || $whs eq "" || $wpws eq ""} { puts "ERROR: could not read the timing summary"; exit 1 }
if {$wns < 0 || $whs < 0 || $wpws < 0} { set met 0 }
set period [get_property PERIOD [get_clocks clk_dut]]

proc ucount {u name} {
	foreach line [split $u "\n"] {
		set f [split $line "|"]
		if {[llength $f] > 2 && [string trim [lindex $f 1]] eq $name} { return [string trim [lindex $f 2]] }
	}
	return "?"
}
set u  [report_utilization -return_string]
set ud [report_utilization -cells [get_cells $CFG(dut_inst)] -return_string]
set fh [open $OUT/result.txt w]
puts $fh "design=$design"
puts $fh "fclk_khz=$CFG(fclk_khz)"
puts $fh "clk_dut_period_ns=$period"
puts $fh "mmcm=$CFG(mmcm)"
puts $fh "impl=$strat"
puts $fh "wns_ns=$wns"
puts $fh "tns_ns=$tns"
puts $fh "whs_ns=$whs"
puts $fh "wpws_ns=$wpws"
puts $fh "timing_met=$met"
puts $fh "total_lut=[ucount $u {CLB LUTs}]"
puts $fh "total_ff=[ucount $u {CLB Registers}]"
puts $fh "total_bram_tiles=[ucount $u {Block RAM Tile}]"
puts $fh "total_dsp=[ucount $u {DSPs}]"
puts $fh "dut_lut=[ucount $ud {CLB LUTs}]"
puts $fh "dut_ff=[ucount $ud {CLB Registers}]"
puts $fh "dut_bram_tiles=[ucount $ud {Block RAM Tile}]"
puts $fh "dut_dsp=[ucount $ud {DSPs}]"
close $fh
puts "BUILD_RESULT $tag WNS=$wns TNS=$tns WHS=$whs WPWS=$wpws met=$met"

set bit $proj/pwr_$design.runs/impl_1/pwr_board_top.bit
if {![file exists $bit]} { puts "ERROR: no bitstream"; exit 1 }
file copy -force $bit $OUT/pwr_$design.bit
write_hw_platform -fixed -include_bit -force $OUT/pwr_$design.xsa
puts "BUILD DONE $design"
