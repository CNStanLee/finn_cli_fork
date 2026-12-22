#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22: packs the xclbin of r18_hls_12k_u55c after its link: this machine has no XRT, so the flow fails in the last step (xclbinutil); it is repeated with the xclbinutil of Vitis.
# Waits for the unit of the link, checks that a routed bitstream is there, and copies the result to output/bitfile/finn-accel.xclbin.  Then make_dense12k.sh packs the board run.
set -u
U=r18-dense12k-u55c; R=/mnt/data6/finn_plus_work/paper_builds/r18_hls_12k_u55c; L=$R/FINN_TMP/vitis_link_device_0_k7f1dsqv; O=$R/finish.log
while systemctl --user is-active -q $U; do sleep 10; done
echo "link unit ended $(date '+%F %T')" >> $O
cd $L || exit 2
if [ ! -s a.xclbin ]; then
	source /mnt/data6/finn_plus_work/env.sh > /dev/null 2>&1; unset XILINX_XRT; export PLATFORM_REPO_PATHS=/mnt/data6/xilinx_platforms
	grep -E '^ *v\+\+' run_link.sh | head -1 | sed 's/$/ --from_step xclbinutil/' > finish_cmd.sh; cat finish_cmd.sh >> $O
	bash finish_cmd.sh >> $O 2>&1; echo "xclbinutil step rc $? $(date '+%F %T')" >> $O
fi
x=$(ls -t *.xclbin 2>/dev/null | head -1); [ -n "$x" ] || { echo "no xclbin" >> $O; exit 1; }
mkdir -p $R/output/bitfile; cp "$x" $R/output/bitfile/finn-accel.xclbin; ls -la $R/output/bitfile >> $O; sha256sum $R/output/bitfile/finn-accel.xclbin >> $O
