#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# drain.sh <GB> <unit>...: lets a frozen front half of mine run until the synthesis runs it holds have finished and it uses less than <GB>, then freezes it again.
# A unit that was frozen in the middle of a synthesis keeps its memory, this gives it back while a link needs it.  At most five minutes per unit.
lim=$1; shift; L=/mnt/data6/finn_plus_work/watchdog/mem_guard.log
use() { systemctl --user show "$1.service" -p MemoryCurrent --value | awk '{printf "%d", $1 / 2^20}'; }
for u in "$@"; do
  [ "$(systemctl --user show "$u.service" -p FreezerState --value)" = frozen ] || { echo "$u is not frozen"; continue; }
  a=$(use "$u"); systemctl --user thaw "$u.service"; t=0
  while [ "$(use "$u")" -gt $((lim * 1024)) ] && [ $t -lt 600 ]; do sleep .5; t=$((t + 1)); done
  systemctl --user freeze "$u.service"; echo "$(date "+%F %T") drained $u from $a to $(use "$u") MB in $((t / 2)) s, $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MB available" | tee -a $L
done
