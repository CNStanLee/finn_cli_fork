#!/bin/bash
# usage: run_build2.sh MODEL VARIANT   builds from the streamlined integer model
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/latency
m=$1; v=$2
finn build build_${m}_${v}.yaml ${m}_int.onnx -b /mnt/data6/finn_plus_work/latency/tmp_${m}_${v} -n 2 -s --batch > log_${m}_${v}.txt 2>&1
echo "exit $?" >> log_${m}_${v}.txt
