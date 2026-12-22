#!/bin/bash
# usage: one45.sh <build dir>: placed build with tree x42 through fold_pilot.py (weight memories up to 64 words in LUTRAM), RTL check count
# 2026-12-18 10:50: LD_LIBRARY_PATH set here as finn.interface.run_finn.xilinx_ld_library_paths() would: under fold_pilot.py
# ensure_ld_library_path cannot re-exec (argv[0] is "finn"), so the in-process XSI simulator could not load librdi_simulator_kernel.so.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu/:$XILINX_VIVADO/lib/lnx64.o:$XILINX_HLS/lnx64/tools/fpo_v7_1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
root=/mnt/data6/finn_plus_work/worktrees/x42; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
start=$(date +%s)
python3 /mnt/data6/finn_plus_work/ablation/x45/fold_pilot.py build build.yaml "$(cat model_path.txt)" --build-path "$1/FINN_TMP" -n 1 --batch > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
d=$1/output/verification_output
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s, check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"
