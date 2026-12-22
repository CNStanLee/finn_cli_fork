#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# The routed checkpoint comes out of paper_builds/r18_hls_8k/FINN_TMP.tar.zst and is removed afterwards.  Starts when 17 GB of memory have been available for a minute.
B=/mnt/data6/finn_plus_work; D=$B/scratch/dcp8k/FINN_TMP/vivado_stitch_proj_mgrf73lv/finn_design_routed.dcp
set +u; source $B/env.sh > /dev/null 2>&1; cd $B/paper_builds/util_hier/x6 || exit 2
n=0; while [ $n -lt 3 ]; do sleep 20; a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); [ "$a" -ge 17 ] && n=$((n + 1)) || n=0; done
echo "r18_hls_8k start $(date "+%F %T")" >> run.log
vivado -mode batch -nojournal -log r18_hls_8k.log -source ../hier.tcl -tclargs $D r18_hls_8k.rpt > /dev/null 2>&1; rc=$?
echo "r18_hls_8k rc $rc $(date "+%F %T")" >> run.log
[ $rc = 0 ] && rm -f "$D"
exit $rc
