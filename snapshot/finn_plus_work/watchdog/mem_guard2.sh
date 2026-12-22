#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# mem_guard2.sh <low GB> <high GB> <unit>...: like mem_guard.sh, but freezes a unit of mine at a moment when it holds little memory (below 3 GB, between two synthesis runs),
# since a unit frozen in the middle of a synthesis keeps its 5 GB.  Only below 3 GB of available memory it freezes at once.  The units are named in the order of their priority:
# the last one is frozen first and the first one goes on first.  Units that are not listed are never touched.
lo=$1; hi=$2; shift 2; units=("$@"); L=/mnt/data6/finn_plus_work/watchdog/mem_guard.log
av() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
use() { systemctl --user show "$1.service" -p MemoryCurrent --value | awk '{printf "%d", $1 / 2^20}'; }
st() { systemctl --user show "$1.service" -p FreezerState --value; }
act() { systemctl --user is-active -q "$1.service"; }
trap 'for u in "${units[@]}"; do act "$u" && [ "$(st "$u")" = frozen ] && systemctl --user thaw "$u.service"; done' EXIT
last=0
while :; do
  a=$(av); n=${#units[@]}
  if [ "$a" -lt "$lo" ]; then
    for ((i = n - 1; i >= 0; i--)); do u=${units[$i]}; act "$u" || continue; [ "$(st "$u")" = running ] || continue
      m=$(use "$u"); if [ "$m" -lt 3072 ] || [ "$a" -lt 3 ]; then systemctl --user freeze "$u.service"; echo "$(date "+%F %T") $a GB available, froze $u at $m MB" >> $L; last=$(date +%s); break; fi; done
  elif [ "$a" -gt "$hi" ] && [ $(($(date +%s) - last)) -gt 45 ]; then
    for u in "${units[@]}"; do act "$u" || continue; [ "$(st "$u")" = frozen ] || continue
      systemctl --user thaw "$u.service"; echo "$(date "+%F %T") $a GB available, thawed $u" >> $L; last=$(date +%s); break; done
  fi
  sleep 1
done
