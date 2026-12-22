#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22: frame interval of the ResNet-18 designs over ten frames with the input as fast as it is taken, as on the board (the flow's own simulation has five frames). Two at a time. Unit r18-steady.
H=/mnt/data6/finn_plus_work/paper_builds/check_rtl; S=r18_1of4_ft_expected_f32.bin; DN=r18_dense_expected_f32.bin
printf '%s\n' "r18_reorder_lr_12k $S 10 0" "r18_hls_12k $DN 10 0" "r18_reorder_12k $S 10 0" "r18_1of4_12k $S 10 0" "r18_hls_8k $DN 10 0" "r18_reorder_8k $S 10 0" "r18_hybrid_12k $S 10 0" "r18_1of4_8k $S 10 0" "r18_hybrid_8k $S 10 0" |
	xargs -P 2 -L 1 bash -c 'H=/mnt/data6/finn_plus_work/paper_builds/check_rtl; $H/steady.sh "$@" > $H/$1.steady.console 2>&1; echo "$1 $(grep RESULT $H/$1.steady.txt) $(date "+%F %T")" >> $H/steady.log' _
echo "steady done $(date '+%F %T')" >> $H/steady.log
