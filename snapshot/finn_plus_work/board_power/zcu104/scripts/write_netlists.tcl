# Copyright (C) 2026, Changhong Li
#
# vivado -mode batch -source scripts/write_netlists.tcl -tclargs <design>
# Functional simulation netlist of the complete placed-and-routed PL design (pwr_board_top as it is in the
# bitstream: MMCM, clock gate, harness with the ROM contents in LUT INITs, the DUT after synthesis and
# optimisation) for harness/sim/run_sim.sh, scenario "postroute". Written to build/<design>/netlist/.
set ROOT   [file dirname [file dirname [file normalize [info script]]]]
set design [lindex $argv 0]
set B $ROOT/build/$design
open_project $B/vivado/pwr_$design.xpr
open_run impl_1
file delete -force $B/netlist
file mkdir $B/netlist
write_verilog -mode funcsim -force $B/netlist/pwr_board_top_funcsim.v
puts "NETLISTS DONE"
