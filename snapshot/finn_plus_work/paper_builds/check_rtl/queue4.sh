#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22: output checks of X51, X54, X61a and X62, each as soon as its stitched network is there, next to the back halves; one at a time.  A missing reference is computed first.
# usage: queue4.sh <build> <reference> <images> <cycles per frame> [the same for the next build ...]
B=/mnt/data6/finn_plus_work/paper_builds; H=$B/check_rtl
declare -a todo; while [ $# -ge 4 ]; do todo+=("$1 $2 $3 $4"); shift 4; done
while [ ${#todo[@]} -gt 0 ]; do
	rest=()
	for t in "${todo[@]}"; do set -- $t
		if [ -s "$B/$1/front.txt" ]; then
			if [ "$(cut -d' ' -f1 "$B/$1/front.txt")" != 0 ]; then echo "$1: front half failed" >> $H/queue.log; continue; fi
			while [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -lt 12 ]; do sleep 30; done
			[ -s /mnt/data6/finn_plus_work/board_power/u55c/data/$2 ] || /mnt/data6/finn_plus_work/board_power/u55c/scripts/run_gen_ref20.sh "$1"
			$H/check_net2.sh "$1" "$2" "$3" "$4" > "$H/$1.console" 2>&1; echo "$1 $(grep RESULT "$H/$1.txt") $(date '+%F %T')" >> $H/queue.log
		else rest+=("$t"); fi
	done
	todo=("${rest[@]}"); [ ${#todo[@]} -gt 0 ] && sleep 60
done
echo "queue4 done $(date '+%F %T')" >> $H/queue.log
