#!/bin/bash
# hardware for checkpoints in picks/: hw_batch2.sh DATA STAGES NAME...   (two at a time)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/hgq
data=$1; stages=$2; shift 2
while [ $# -gt 0 ]; do
  for n in $1 $2; do
    [ -n "$n" ] && python hgq_hw2.py picks/$n.keras hw/${n}_s$stages --data $data --variant da4ml --stages $stages > hw/${n}_s$stages.log 2>&1 &
  done
  wait
  shift; [ $# -gt 0 ] && shift
done
echo done
