#!/bin/bash
# 2026-12-18: hierarchical utilization of r18_reorder_12k (1:4 with input reordering, 12k FPS) as placed, for the comparison of the 12k FPS designs (X6). Reads a hard link of the routed checkpoint, removed afterwards.
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh > /dev/null 2>&1; cd $B/paper_builds/util_hier/x6 || exit 2
vivado -mode batch -nojournal -log r18_reorder_12k.log -source ../hier.tcl -tclargs dcp/r18_reorder_12k.dcp r18_reorder_12k.rpt > /dev/null 2>&1; rc=$?
echo "r18_reorder_12k rc $rc $(date "+%F %T")" >> run.log
rm -f dcp/r18_reorder_12k.dcp; rmdir dcp 2>/dev/null
exit $rc
