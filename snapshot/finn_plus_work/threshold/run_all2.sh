#!/bin/bash
# usage: run_all.sh  -- runs every configuration of the threshold sweep, 10 at a time
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/threshold
{
for size in "64 64" "256 64" "256 256" "1024 256" "512 512" "1024 1024" "576 64" "1152 128" "2304 256" "4608 512"; do
  for w in 2 4 8; do
    echo "$size $w auto random"
    echo "$size $w auto balanced"
    if [ $w != 2 ]; then echo "$size $w hls random"; fi
  done
done
} | grep -v -x -F -f done.txt | xargs -P 12 -L 1 bash -c 'python sweep2.py $0 $1 $2 --impl $3 --pattern $4 > out/$0x$1_w$2_$3_$4.jsonl 2> out/$0x$1_w$2_$3_$4.log; echo "done $0x$1 w$2 $3 $4 rc=$?"'
