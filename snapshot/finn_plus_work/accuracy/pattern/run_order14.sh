#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22 05:53: a better order, with the network whose groups double from stage to stage (1248) for the remaining seeds (ratio per stage first, then the channel baselines).  Waits for the run that is on the GPU, ends my queues
# acc-q10 and acc-q12, which hold the same runs in another order, and goes on with run_pattern8.sh.  Own unit: acc-q14.
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
while ! grep -q "ch25_hess_global seed 0 try 1: rc" run.log; do systemctl --user is-active -q acc-q10 || break; sleep 1; done
systemctl --user stop acc-q10 acc-q12; echo "stopped 10 and 12, rest in 14 $(date '+%F %T')" >> run.log
exec ./run_pattern8.sh lane_1248:0 lane_mix8:1 lane_early8:1 lane_2228:1 lane_1248:1 lane_mix8:2 lane_early8:2 lane_2228:2 lane_1248:2 lane_1of8:1 lane_1of8:2 ch25_hess_layer:1 ch25_hess_global:1 ch25_hess_layer:2 ch25_hess_global:2 lane_mix16:0
