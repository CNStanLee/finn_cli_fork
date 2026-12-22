#!/bin/bash
# 2026-12-22 10:10: r18-px12 (three workers) rests while r18-re500 simulates on 6-13, so that the short jobs have the cores 14-19; its back half has to wait for r18-adj12 anyway. It goes on when the simulation is over, or as soon as r18-adj12 has its front half, at the latest after 110 minutes.
s=$(date +%s); while :; do sleep 20; [ $(( $(date +%s) - s )) -gt 6600 ] && break; [ -s /mnt/data6/finn_plus_work/paper_builds/r18_adj_12k/front.txt ] && break; tail -n 4 /mnt/data6/finn_plus_work/watchdog/guard5.log | grep -q "simulation: None" && break; done
systemctl --user thaw r18-px12.service; echo "$(date '+%F %T') thawed r18-px12 (thaw_px12.sh)" >> /mnt/data6/finn_plus_work/watchdog/guard5.log
