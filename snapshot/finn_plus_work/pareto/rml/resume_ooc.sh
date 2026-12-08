#!/bin/bash
# usage: resume_ooc.sh <build dir>
# Resume a RadioML build from step_create_stitched_ip on run/paper-rml2 (paper-rml plus the fifo.sv
# parameter defaults, without which the 3072-deep URAM FIFO fails OOC synthesis), keeping FINN_TMP and
# the FIFO sizing of the first run. The first run's result and log are kept as *_attempt1.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/paper-rml2
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$1" || exit 2
[ -f result.txt ] && mv result.txt result_attempt1.txt
cp output/build_dataflow.log output/build_dataflow_attempt1.log
cp console.log console_attempt1.log
start=$(date +%s)
finn build build.yaml "$(cat model_path.txt)" --build-path "$1/FINN_TMP" -n "${FINN_WORKERS:-1}" --batch \
    --start step_create_stitched_ip > console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > result.txt
echo "$(basename "$1"): exit $rc after $(( $(date +%s) - start ))s"
