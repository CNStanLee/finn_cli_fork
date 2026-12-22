read_verilog -sv reorder.sv
synth_design -top reorder -part xcu55c-fsvh2892-2L-e -mode out_of_context
create_clock -period 5 [get_ports clk]
opt_design; place_design; route_design
report_utilization -file util.rpt
puts "WNS [get_property SLACK [get_timing_paths]]"
