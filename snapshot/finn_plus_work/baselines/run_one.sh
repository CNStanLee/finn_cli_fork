#!/bin/bash
# usage: run_one.sh <dir with build.yaml and model_path.txt> <finn source dir>
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
# the source directory and the repository root: finn-rtllib and the other top-level
# modules are resolved from the root
export PYTHONPATH="$2:$(dirname "$2")"
cd "$1" || exit 2
rm -rf output FINN_TMP
start=$(date +%s)
finn build build.yaml "$(cat model_path.txt)" --build-path "$1/FINN_TMP" -n "${FINN_WORKERS:-3}" --batch > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$(dirname "$1")")/$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
