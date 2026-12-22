#!/bin/bash
# usage: resume_stitch.sh <build dir> <source tree root>
# Like resume_ooc.sh, but from step_create_stitched_ip on: for a build whose hardware generation and FIFO sizing are done (FINN_TMP kept, output/intermediate_models/step_generate_hardware.onnx).
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root="$2"
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
model="$1/output/intermediate_models/step_generate_hardware.onnx"
[ -f "$model" ] && [ -d FINN_TMP ] || exit 3
[ -f build_dataflow_attempt1.log ] || cp output/build_dataflow.log build_dataflow_attempt1.log
[ -f console_attempt1.log ] || cp console.log console_attempt1.log
[ -f result_attempt1.txt ] || cp result.txt result_attempt1.txt
rm -f result.txt
start=$(date +%s)
finn build build.yaml "$model" --build-path "$1/FINN_TMP" -n "${FINN_WORKERS:-3}" --batch --start step_create_stitched_ip > console_resume.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
