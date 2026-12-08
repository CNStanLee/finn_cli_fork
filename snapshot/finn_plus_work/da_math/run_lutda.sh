#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/finn_plus_work/worktrees/hgq-import/src:/mnt/data6/finn_plus_work/da_math
cd /mnt/data6/finn_plus_work/da_math
for n in jsc_w4w2a2 jsc_w4a4 cybsec_trained; do
  echo "=== $n $(date +%T)"
  python lutda_cost.py ../latency/${n}_int.onnx out/lutda_${n}.json 2>&1 | grep -v -i warn
done
echo "=== done $(date +%T)"
