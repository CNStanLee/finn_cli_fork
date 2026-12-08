#!/bin/bash
# deeper pipelines at a 2 ns target for the two frontier points of the extra seeds
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/hgq
for n in ug853 uh565; do
  python hgq_hw2.py picks/$n.keras hw/${n}_s8p2 --data unsw --variant da4ml --stages 8 --period 2.0 > hw/${n}_s8p2.log 2>&1 &
done
wait
echo done
