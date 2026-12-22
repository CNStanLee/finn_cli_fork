#!/bin/bash
# 2026-12-17: hierarchical utilization of r18_hybrid_12k as placed, for the comparison of the three 12k FPS designs (X6). Reads the routed checkpoint only.
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh > /dev/null 2>&1; cd $B/paper_builds/util_hier/x6 || exit 2
vivado -mode batch -nojournal -log r18_hybrid_12k.log -source ../hier.tcl -tclargs dcp/r18_hybrid_12k.dcp r18_hybrid_12k.rpt > /dev/null 2>&1; echo "r18_hybrid_12k rc $? $(date "+%F %T")" >> run.log
