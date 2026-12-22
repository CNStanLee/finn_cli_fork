#!/bin/bash
# 2026-12-17: starts run_pattern3.sh as acc-pattern.service (the other project's queue leaves idle windows for that name) once run_pattern2.sh is over
while systemctl --user is-active -q acc-pattern.service; do sleep 30; done
systemd-run --user --unit=acc-pattern --collect -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 /mnt/data6/finn_plus_work/accuracy/pattern/run_pattern3.sh
