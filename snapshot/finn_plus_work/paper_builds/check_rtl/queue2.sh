#!/bin/bash
# 2026-12-22: output check of the two dense ResNet-18 builds that queue1.sh leaves out: 12,000 FPS (HLS units, also being linked for the U55C) and 500 FPS with RTL units; after queue1.sh, two at a time
H=/mnt/data6/finn_plus_work/paper_builds/check_rtl; DN=r18_dense_expected_f32.bin
while ! grep -q "^queue1 done" $H/queue.log 2>/dev/null; do systemctl --user is-active -q r18-rtl-q1 || break; sleep 30; done
printf '%s\n' "r18_hls_12k $DN 2 18176" "r18_dense_rtl $DN 2 393216" |
	xargs -P 2 -L 1 bash -c '/mnt/data6/finn_plus_work/paper_builds/check_rtl/check_net.sh "$@" > /mnt/data6/finn_plus_work/paper_builds/check_rtl/$1.console 2>&1' _
echo "queue2 done $(date '+%F %T')" >> $H/queue.log
