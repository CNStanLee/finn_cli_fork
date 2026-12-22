lassign $argv dcp out
open_checkpoint $dcp
report_utilization -hierarchical -hierarchical_depth 3 -file $out
