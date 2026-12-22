lassign $argv dcp out
open_checkpoint $dcp
report_utilization -hierarchical -hierarchical_depth 8 -cells [get_cells -hier -filter {NAME =~ "*MVAU_rtl_0" && IS_PRIMITIVE == 0}] -file $out
