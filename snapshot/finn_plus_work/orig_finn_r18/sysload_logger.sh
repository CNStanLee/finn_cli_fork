#!/bin/bash
# Every 2 min: load, memory, the original-FINN container's memory, and which other job scopes run,
# so the report can say what else shared the machine during each build step.
W=/mnt/data6/finn_plus_work/orig_finn_r18
OUT=$W/runs/full/sysload.log
mkdir -p $W/runs/full
while true; do
  units=$(systemctl --user list-units --type=scope --state=active --no-legend 2>/dev/null \
    | awk '{print $1}' | grep -vE '^(app-|init|snap|vte-)' | tr '\n' ' ')
  cmem=$(docker stats --no-stream --format '{{.MemUsage}}' origfinn-full 2>/dev/null)
  echo "$(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg) avail_mem_GB=$(free -g | awk '/Mem:/{print $7}') container_mem=[$cmem] scopes=[$units]" >> $OUT
  if [ -f $W/runs/full/result.txt ]; then break; fi
  sleep 120
done
