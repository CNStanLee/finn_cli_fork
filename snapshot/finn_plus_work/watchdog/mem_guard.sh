#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# mem_guard.sh <low GB> <high GB> <unit>...: freezes the named units of mine one after the other while less than <low> GB of memory is available,
# and lets them go on when more than <high> GB is.  Protects a running link; units that are not listed are never touched.
lo=$1; hi=$2; shift 2; L=/mnt/data6/finn_plus_work/watchdog/mem_guard.log; frozen=()
av() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
trap 'for u in "${frozen[@]}"; do systemctl --user thaw "$u.service"; done' EXIT
while :; do
  a=$(av)
  if [ "$a" -lt "$lo" ]; then
    for u in "$@"; do case " ${frozen[*]} " in *" $u "*) continue;; esac
      systemctl --user is-active -q "$u" || continue
      systemctl --user freeze "$u.service" && { frozen+=("$u"); echo "$(date "+%F %T") $a GB available, froze $u" >> $L; }; break; done
  elif [ "$a" -gt "$hi" ] && [ ${#frozen[@]} -gt 0 ]; then
    u=${frozen[-1]}; unset 'frozen[-1]'; systemctl --user thaw "$u.service"; echo "$(date "+%F %T") $a GB available, thawed $u" >> $L; sleep 60
  fi
  sleep 5
done
