# Copyright (C) 2026, Changhong Li
# Utilisation of every node of the routed LeNet-5 designs. argv: list of "<name> <dcp>" pairs.
set_param general.maxThreads 2
foreach {name dcp} $argv {
    open_checkpoint $dcp
    report_utilization -hierarchical -hierarchical_depth 4 -file /mnt/data6/finn_plus_work/lenet_mx/hier/$name.rpt
    close_design
}
