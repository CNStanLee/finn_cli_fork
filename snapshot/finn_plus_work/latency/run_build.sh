#!/bin/bash
# usage: run_build.sh MODEL VARIANT   (memory-capped by the caller)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/latency
m=$1; v=$2
finn build build_${m}_${v}.yaml ${m}.onnx -b /mnt/data6/finn_plus_work/latency/tmp_${m}_${v} -n 2 -s --batch > log_${m}_${v}.txt 2>&1
echo "exit $?" >> log_${m}_${v}.txt
