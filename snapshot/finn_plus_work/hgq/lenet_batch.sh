#!/bin/bash
# convolution kernels of LeNet-5 checkpoints: RTL, simulation, place and route (two at a time)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/hgq
while [ $# -gt 0 ]; do
  for n in $1 $2; do
    [ -n "$n" ] && python lenet_hw.py picks/$n.keras hw/$n --convonly > hw/$n.log 2>&1 &
  done
  wait
  shift; [ $# -gt 0 ] && shift
done
echo done
