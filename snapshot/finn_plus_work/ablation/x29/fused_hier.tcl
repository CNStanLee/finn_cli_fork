# usage: vivado -mode batch -source fused_hier.tcl -tclargs <routed dcp> <out rpt>
lassign $argv dcp out
set_param general.maxThreads 2
open_checkpoint $dcp
report_utilization -hierarchical -hierarchical_depth 7 -cells [get_cells -hierarchical -filter {NAME =~ *finn_design_i/FusedLayers_rtl_?}] -file $out
foreach i {0 1 2 3} {
	set c [get_cells -hierarchical -filter "NAME =~ *finn_design_i/FusedLayers_rtl_$i/* && IS_PRIMITIVE"]
	puts "fused $i"
	set n [dict create]
	foreach x $c { dict incr n [get_property REF_NAME $x] }
	puts $n
}
