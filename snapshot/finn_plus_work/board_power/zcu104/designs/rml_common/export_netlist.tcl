# Copyright (C) 2026, Changhong Li
#
# Functional netlist of a FINN stitched IP as FINN implemented it out of context (finn_design_routed.dcp of
# step_out_of_context_synthesis): vivado -mode batch -source export_netlist.tcl -tclargs <routed.dcp> <out_dir>
# Writes <out_dir>/finn_design_wrapper_netlist.v (UNISIM primitives, memory contents as INIT parameters),
# <out_dir>/ooc_utilization.rpt and <out_dir>/ports.txt. Used as the design source of the board-power build: the
# RTL of the build can no longer be synthesised as it was (build_dense: FINN_TMP cleaned, memory initialisation
# files deleted), and the netlist is exactly the design of the build's OOC resource and timing figures.
set dcp [lindex $argv 0]
set out [lindex $argv 1]
file mkdir $out
set_param general.maxThreads 8
open_checkpoint $dcp
puts "TOP [get_property TOP [current_design]] PART [get_property PART [current_design]]"
report_utilization -file $out/ooc_utilization.rpt
set fh [open $out/ports.txt w]
foreach p [lsort [get_ports]] { puts $fh "$p [get_property DIRECTION $p]" }
close $fh
# structural netlist for synthesis (a funcsim netlist is refused by synth_design: Synth 8-5832)
write_verilog -mode design -force $out/finn_design_wrapper_netlist.v
puts "NETLIST DONE"
