#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22: U55C xclbins of the ResNet-18 designs with ratios for their target (X62a, 12,000 FPS, and X62b, 500 FPS), for the measured power in Table 13.
# Waits until the five builds of the day are over, since a link takes up to 40 GB. Unit r18-u55c-px.
set -u
P=/mnt/data6/finn_plus_work/paper_builds; L=$P/queue_px_u55c.log; cd $P
for u in r18-adj12 r18-re500 r18-lr8 r18-px12 r18-px5 r18-rtl-q4; do while systemctl --user is-active -q "$u"; do sleep 60; done; done
for b in "$@"; do
	[ "$(cut -d' ' -f1 "$b/result.txt" 2>/dev/null)" = 0 ] || { echo "$(date '+%F %T') $b has no result, skipped" >> $L; continue; }
	[ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 18 ] || { echo "$(date '+%F %T') less than 18 GB on data6" >> $L; exit 1; }
	[ -e "$b/FINN_TMP" ] || tar --zstd -xf "$b/FINN_TMP.tar.zst" -C "$b" --wildcards 'FINN_TMP/code_gen_ipgen_*' || { echo "$(date '+%F %T') $b: restore failed" >> $L; continue; }
	echo "$(date '+%F %T') $b starts" >> $L
	FINN_WORKERS=4 ./run_u55c2.sh "$b" /mnt/data6/finn_plus_work/worktrees/x62 >> $L 2>&1
	echo "$(date '+%F %T') $b $(cat ${b}_u55c/result.txt)" >> $L
done
echo "$(date '+%F %T') all done" >> $L
