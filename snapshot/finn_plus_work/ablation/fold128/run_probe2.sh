#!/bin/bash
# 2026-12-18: estimates of r18 1:4 at 12k with tree x41 and weight memories up to 64 / 511 words deep in distributed RAM (fold_probe2.py)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/x41
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
D=/mnt/data6/finn_plus_work/ablation/fold128
for n in 64 511; do
  d=$D/est_lutram${n}@12000; cd $d
  start=$(date +%s)
  FOLD_PROBE_LUTRAM_DEPTH=$n FOLD_PROBE_OUT=$D/probe_lutram${n}.jsonl python3 $D/fold_probe2.py build build.yaml "$(cat model_path.txt)" --build-path "$d/FINN_TMP" -n 2 --batch > console.log 2>&1
  echo "$? $(( $(date +%s) - start ))" > result.txt
done
