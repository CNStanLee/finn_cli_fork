#!/bin/bash
# usage: run_sfcsr.sh   -- N:M masks on the existing sparse core, one size at a time
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork:/mnt/data6/finn_plus_work/threshold
cd /mnt/data6/finn_plus_work/nm
for cfg in "256 64 4 auto" "256 64 4 hls" "256 256 2 auto" "256 256 4 auto" "1024 256 2 auto" "1024 256 4 auto"; do
  set -- $cfg
  python nm_sfcsr.py $1 $2 $3 --impl $4 > sfcsr/$1x$2_w$3$( [ $4 = hls ] && echo _hls ).jsonl 2> sfcsr/$1x$2_w$3_$4.log
  echo "done $cfg rc=$?"
done
echo "sfcsr done"
