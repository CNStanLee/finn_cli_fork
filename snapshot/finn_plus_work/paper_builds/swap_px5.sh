#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# swap_px5.sh, 2026-12-22: as soon as the front half of r18_px500_500 comes to the stitched project, hand it over to restitch.sh (tree x64, minutes instead of 2 hours), then restart
# the queue of the U55C links, which waits for the units by name.  Touches only r18-px5.service and r18-u55c-px.service.
R=/mnt/data6/finn_plus_work/paper_builds; X=/mnt/data6/finn_plus_work/worktrees/x64; G=$R/r18_px500_500/output/build_dataflow.log
until grep -q "Running step: step_create_stitched_ip" "$G" 2>/dev/null; do systemctl --user is-active -q r18-px5.service || { echo "$(date +%T) r18-px5 ended before the stitching"; tail -3 "$G"; exit 1; }; sleep 10; done
systemctl --user stop r18-px5.service; systemctl --user reset-failed r18-px5.service 2>/dev/null
systemd-run --user --collect --unit=r18-px5 -p MemoryMax=14G -p MemorySwapMax=0 -p OOMScoreAdjust=500 /usr/bin/taskset -c 6-19 /usr/bin/nice -n 19 $R/restitch.sh $R/r18_px500_500 $X r18-px5
systemctl --user stop r18-u55c-px.service; systemctl --user reset-failed r18-u55c-px.service 2>/dev/null
systemd-run --user --collect --unit=r18-u55c-px -p MemoryMax=46G -p MemorySwapMax=0 -p OOMScoreAdjust=500 /usr/bin/taskset -c 6-19 /usr/bin/nice -n 19 $R/queue_px_u55c.sh r18_px12k_12k r18_px500_500
echo "$(date +%T) r18-px5 handed over"; sleep 5; systemctl --user is-active r18-px5.service r18-u55c-px.service
