# Out-of-context synthesis of one MVU core for a quick resource/timing comparison.
# args: <name> <top> <clk_ns> <sources...> -- <generic=value ...>
set name [lindex $argv 0]
set top  [lindex $argv 1]
set clk  [lindex $argv 2]
set split [lsearch $argv "--"]
set sources  [lrange $argv 3 [expr {$split - 1}]]
set generics [lrange $argv [expr {$split + 1}] end]
foreach f $sources { read_verilog -sv $f }
set gargs {}
foreach g $generics { lappend gargs -generic $g }
synth_design -top $top -part xczu7ev-ffvc1156-2-e -mode out_of_context {*}$gargs
create_clock -period $clk -name clk [get_ports ap_clk]
report_utilization -file ${name}_util.rpt
report_timing_summary -file ${name}_timing.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "RESULT $name WNS=$wns"
