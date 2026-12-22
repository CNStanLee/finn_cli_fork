#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# two_halves_par.sh <build dir> <source tree root> <own unit> <file to wait for before the front half, or -> <units to wait for before the back half>...
# 2026-12-22: as two_halves.sh, but the front half takes the free cores (FRONT_CORES, FRONT_N workers), so several front halves run side by side,
# and the back halves queue on a lock, so the first that is ready goes first.  A back half of two_halves.sh (r18_adj_12k) is seen through two_halves.log.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
D="$1"; root="$2"; U="$3"; W="$4"; shift 4; N=$(basename "$D"); L=/mnt/data6/finn_plus_work/paper_builds/two_halves.log
say() { echo "$N $* $(date "+%F %T")" >> $L; }
say waiting; if [ "$W" != - ]; then while [ ! -s "$W" ]; do sleep 30; done; fi
[ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 18 ] || { say "less than 18 GB on data6"; exit 1; }
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$D" || exit 2; rm -rf "$D/output" "$D/FINN_TMP"; rm -f result.txt front.txt
sed 's/^stop_step: .*/stop_step: step_create_stitched_ip/' build.yaml > build_front.yaml; grep -q "^stop_step: step_create_stitched_ip" build_front.yaml || { say "no stop_step"; exit 3; }
start=$(date +%s); say "front half on ${FRONT_CORES:-12-19}, ${FRONT_N:-4} workers"
choom -n 1000 -- taskset -c "${FRONT_CORES:-12-19}" finn build build_front.yaml "$(cat model_path.txt)" --build-path "$D/FINN_TMP" -n "${FRONT_N:-4}" --batch > console.log 2>&1; rc=$?
echo "$rc $(( $(date +%s) - start ))" > front.txt; say "front half exit $rc"
if [ $rc -ne 0 ] || [ ! -f output/intermediate_models/step_create_stitched_ip.onnx ]; then echo "$rc $(( $(date +%s) - start ))" > result.txt; exit 4; fi
exec 9> /mnt/data6/finn_plus_work/paper_builds/back.lock; flock 9; say "has the lock of the back halves"
for u in "$@"; do while systemctl --user is-active -q "$u"; do sleep 30; done; done
while grep -q "^r18_adj_12k back half 20" $L && ! grep -q "^r18_adj_12k back half exit" $L; do sleep 30; done
systemctl --user set-property --runtime "$U.service" MemoryMax=38G
while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 28 ]; do sleep 30; done
cp output/build_dataflow.log build_dataflow_front.log; b=$(date +%s); say "back half"
taskset -c 12-19 finn build build.yaml "$D/output/intermediate_models/step_create_stitched_ip.onnx" --build-path "$D/FINN_TMP" -n 3 --batch --start step_out_of_context_synthesis > console_back.log 2>&1; rc=$?
echo "$rc $(( $(date +%s) - b + $(cut -d' ' -f2 front.txt) ))" > result.txt; say "back half exit $rc"
