#!/bin/bash
# Copyright (C) 2026, Changhong Li
# usage: run_build_lr.sh <dir with build.yaml and model_path.txt> <source tree root>
# run_build.sh through ablation/x45/fold_pilot.py: the folding search counts weight memories of up to 64 words as LUTRAM and gives the
# sparse layers it folds so ram_style "distributed" (X6 6e, 2026-12-18). LD_LIBRARY_PATH is set here as in ablation/x45/one45.sh, because
# under fold_pilot.py the finn command cannot re-exec itself to set it.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu/:$XILINX_VIVADO/lib/lnx64.o:$XILINX_HLS/lnx64/tools/fpo_v7_1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
root="$2"; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
rm -rf output FINN_TMP
start=$(date +%s)
python3 /mnt/data6/finn_plus_work/ablation/x45/fold_pilot.py build build.yaml "$(cat model_path.txt)" --build-path "$1/FINN_TMP" -n "${FINN_WORKERS:-1}" --batch > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
