# usage: vivado -mode batch -source hier.tcl -tclargs <routed dcp> <out rpt>
lassign $argv dcp out
open_checkpoint $dcp
report_utilization -hierarchical -hierarchical_depth 2 -file $out
