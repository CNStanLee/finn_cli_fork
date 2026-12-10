#!/bin/bash
# Waits for the running jsc_finn chain, then queues the remaining ZCU104 board-power chains (2026-12-10, user: queue long runnable jobs now).
cd /mnt/data6/finn_plus_work/board_power/zcu104
while systemctl --user is-active -q bpwr-zcu104-jsc_finn; do sleep 60; done
echo "jsc_finn chain ended $(date '+%F %T'); starting queue" >> logs/queue.log
bash scripts/start.sh -q "jsc_finn_null unsw_finn unsw_finn_null rv_dense rv_dense_null rv_ours rv_ours_null" >> logs/queue.log 2>&1
