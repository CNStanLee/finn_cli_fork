# X14: place and route one post-synthesis netlist out of context with a given placer directive
# usage: vivado -mode batch -source pnr.tcl -tclargs DCP OUTDIR PERIOD_NS PLACE_DIRECTIVE ROUTE_DIRECTIVE
lassign $argv dcp out per pd rd
set_param general.maxThreads 6
open_checkpoint $dcp
set clk [get_ports -quiet ap_clk]
if {[llength $clk] != 1} { puts "ERROR: no ap_clk port"; exit 3 }
create_clock -name clk -period $per $clk
opt_design
place_design -directive $pd
phys_opt_design
route_design -directive $rd
report_utilization -file $out/util.rpt
report_timing_summary -file $out/timing.rpt
report_route_status -file $out/route.rpt
set w [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set h [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
set f [open $out/wns.txt w]; puts $f $w; close $f
set f [open $out/whs.txt w]; puts $f $h; close $f
set f [open $out/period.txt w]; puts $f $per; close $f
