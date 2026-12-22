#!/bin/bash
# 2026-12-17: hierarchical utilization of r18_hls_6k as placed, against the estimate of X34 (ablation/x34/est_dense_r18@6000). Peak memory of the same step on the 8k builds: 6.3 GB.
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh > /dev/null 2>&1; cd $B/paper_builds/util_hier/x6 || exit 2
vivado -mode batch -nojournal -log r18_hls_6k.log -source ../hier.tcl -tclargs dcp/r18_hls_6k.dcp r18_hls_6k.rpt > /dev/null 2>&1; echo "r18_hls_6k rc $? $(date "+%F %T")" >> run.log
