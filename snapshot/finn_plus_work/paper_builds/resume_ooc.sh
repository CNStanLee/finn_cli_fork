#!/bin/bash
# usage: resume_ooc.sh <build dir> <source tree root>
# Rerun only step_out_of_context_synthesis of a build whose stitched IP exists (FINN_TMP kept).
# FINN reads output/intermediate_models/step_create_stitched_ip.onnx; the earlier log is kept as build_dataflow_attempt1.log.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root="$2"
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
model="$1/output/intermediate_models/step_create_stitched_ip.onnx"
[ -f "$model" ] || exit 3
[ -f build_dataflow_attempt1.log ] || cp output/build_dataflow.log build_dataflow_attempt1.log
rm -f result.txt
start=$(date +%s)
finn build build.yaml "$model" --build-path "$1/FINN_TMP" -n "${FINN_WORKERS:-3}" --batch --start step_out_of_context_synthesis > console_resume.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
