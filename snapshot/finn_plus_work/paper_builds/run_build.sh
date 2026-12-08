#!/bin/bash
# usage: run_build.sh <dir with build.yaml and model_path.txt> <source tree root>
# Like baselines/run_one.sh, but the tree's own finn_xsi is put first on the path, so the
# simulation backends are compiled from that tree (the editable install resolves finn_xsi to
# the main checkout otherwise). The tree needs finn_xsi/finn_xsi/xsi.so (copy it from the
# main checkout, it is built from xsi_bind.cpp).
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root="$2"
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
rm -rf output FINN_TMP
start=$(date +%s)
finn build build.yaml "$(cat model_path.txt)" --build-path "$1/FINN_TMP" -n "${FINN_WORKERS:-1}" --batch > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
