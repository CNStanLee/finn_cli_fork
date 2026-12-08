#!/bin/bash
cd /mnt/data6/finn_plus_work/hgq
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
i=0
for n in "$@"; do
  python hgq_hw.py picks/$n.keras hw/${n}_da3 --variant da4ml --stages 3 > hw/${n}_da3.log 2>&1 &
  i=$((i+1)); if [ $((i % 2)) -eq 0 ]; then wait; fi
done
wait
echo done > hw/batch.done
