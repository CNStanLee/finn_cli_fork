#!/bin/bash
# usage: run_dead.sh -- the sweep with 40 % of the rows empty
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/threshold
{
for size in "64 64" "256 64" "256 256" "1024 256" "600 64"; do
  for w in 2 4; do
    echo "$size $w auto dead40"
    if [ $w != 2 ]; then echo "$size $w hls dead40"; fi
  done
done
echo "600 64 2 auto random"
} | xargs -P 4 -L 1 bash -c 'python sweep3.py $0 $1 $2 --impl $3 --pattern $4 > out/$0x$1_w$2_$3_$4.jsonl 2> out/$0x$1_w$2_$3_$4.log; echo "done $0x$1 w$2 $3 $4 rc=$?"'
