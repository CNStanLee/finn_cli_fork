#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/finn_plus_work/worktrees/hgq-import/src
cd /mnt/data6/finn_plus_work/da_math
for n in jsc_w4w2a2 jsc_w4a4 cybsec_trained; do
  echo "=== $n $(date +%T)"
  python exact_simplify.py ../latency/${n}_int.onnx out/exact_${n}.json 2>&1 | grep -v -i warn
done
echo "=== done $(date +%T)"
