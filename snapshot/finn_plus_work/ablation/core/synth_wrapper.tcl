# usage: -tclargs <wrapper.v> <core.sv> <top> <report>
lassign $argv wrapper core top rpt
read_verilog $wrapper
read_verilog -sv $core
synth_design -top $top -part xczu7ev-ffvc1156-2-e -mode out_of_context
create_clock -period 5 [get_ports ap_clk]
opt_design
report_utilization -file $rpt
