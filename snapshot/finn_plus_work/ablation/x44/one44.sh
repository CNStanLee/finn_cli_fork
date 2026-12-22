#!/bin/bash
# usage: one44.sh <estimate dir> <source tree root> <depth>: estimate with fold_probe2.py (weight memories up to <depth> words in LUTRAM)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
d=$1; root=$2; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$d" || exit 2
start=$(date +%s)
FOLD_PROBE_LUTRAM_DEPTH=$3 FOLD_PROBE_OUT=$d/probe.jsonl python3 /mnt/data6/finn_plus_work/ablation/fold128/fold_probe2.py build build.yaml "$(cat model_path.txt)" --build-path "$d/FINN_TMP" -n 1 --batch > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$d") depth $3: exit $rc after $(( $(date +%s) - start ))s"
