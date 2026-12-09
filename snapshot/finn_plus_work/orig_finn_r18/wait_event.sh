#!/bin/bash
# Block until the full build makes progress or ends: a new "Running step" line, result.txt, a
# Traceback, the container disappearing, or /mnt/data6 below 15 GB free. Prints what happened.
R=/mnt/data6/finn_plus_work/orig_finn_r18/runs/full
L=$R/output/build_dataflow.log
n0=$(grep -c "Running step" $L 2>/dev/null); n0=${n0:-0}
while true; do
  if [ -f $R/result.txt ]; then echo "RESULT $(cat $R/result.txt)"; tail -3 $R/console.log; exit 0; fi
  n=$(grep -c "Running step" $L 2>/dev/null); n=${n:-0}
  if [ "$n" -gt "$n0" ]; then grep "Running step" $L | tail -1; exit 0; fi
  if grep -q "Traceback" $R/console.log 2>/dev/null; then echo "TRACEBACK"; tail -5 $R/console.log; exit 0; fi
  if [ -f $R/console.log ] && [ "$n" -gt 0 ] && ! docker ps --format '{{.Names}}' | grep -qx origfinn-full; then
    sleep 20; [ -f $R/result.txt ] || { echo "CONTAINER GONE without result"; exit 0; }
  fi
  free_gb=$(df -BG --output=avail /mnt/data6 | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -lt 15 ]; then echo "DISK LOW ${free_gb}G"; exit 0; fi
  sleep 30
done
