#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22 06:10: without the network 2228, whose place 1248 takes.  Waits for the run that is on the GPU, ends my queue acc-q15 and goes on with run_pattern9.sh.  Own unit: acc-q17.
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
while ! sed '1,/^start 9/d' run.log | grep -q "ch25_hess_global seed 0 try 1: rc"; do systemctl --user is-active -q acc-q15 || break; sleep 1; done
systemctl --user stop acc-q15; echo "stopped 15, rest in 17 $(date '+%F %T')" >> run.log
exec ./run_pattern9.sh lane_1248:0 lane_mix8:1 lane_early8:1 ch25_hess_global:1 lane_1248:1 lane_mix8:2 lane_early8:2 ch25_hess_global:2 lane_1248:2 lane_1of8:1 lane_1of8:2 ch25_hess_layer:1 ch25_hess_layer:2
