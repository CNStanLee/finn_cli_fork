#!/bin/bash
# Copyright (C) 2026, Changhong Li
# usage: one_est.sh <estimate dir>: estimate with the final code (tree x50: reordering, weights of up to 64 words in LUTs), as x42 but without a probe
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/x50; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
start=$(date +%s)
finn build build.yaml "$(cat model_path.txt)" --build-path "$1/FINN_TMP" -n 1 --batch > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
rm -rf "$1/FINN_TMP"
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
