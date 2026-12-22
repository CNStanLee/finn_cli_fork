#!/bin/bash
# 2026-12-22: output check of the ResNet-18 builds that were never on a board, two at a time (first a design that was verified on the board, as a check of the check)
H=/mnt/data6/finn_plus_work/paper_builds/check_rtl; S=r18_1of4_ft_expected_f32.bin; DN=r18_dense_expected_f32.bin
printf '%s\n' "r18_reorder_lr_12k $S 2 16875" "r18_reorder_8k $S 2 26496" "r18_reorder_12k $S 2 18176" "r18_hls_8k $DN 2 24582" "r18_1of4_12k $S 2 17974" "r18_hybrid_12k $S 2 17974" "r18_1of4_8k $S 2 26540" "r18_hybrid_8k $S 2 26540" |
	xargs -P 2 -L 1 bash -c '/mnt/data6/finn_plus_work/paper_builds/check_rtl/check_net.sh "$@" > /mnt/data6/finn_plus_work/paper_builds/check_rtl/$1.console 2>&1' _
echo "queue1 done $(date '+%F %T')" >> $H/queue.log
