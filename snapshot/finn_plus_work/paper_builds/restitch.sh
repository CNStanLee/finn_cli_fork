#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# restitch.sh <build dir> <source tree root with feature/stitch-speed> <own unit> [units to wait for before the back half]...
# 2026-12-22: goes on with a ResNet-18 build of two_halves*.sh whose layers are generated and simulated.  The trees x50 and x62 add the source files cell by cell,
# so the stitched project takes 3 to 5 hours; with all files added first, each once, it takes minutes.  Then the back half as in two_halves_par.sh, one at a time behind back.lock.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
D="$1"; root="$2"; U="$3"; shift 3; N=$(basename "$D"); L=/mnt/data6/finn_plus_work/paper_builds/two_halves.log
say() { echo "$N $* $(date "+%F %T")" >> $L; }
[ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 18 ] || { say "less than 18 GB on data6"; exit 1; }
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd "$D" || exit 2
M="$D/output/intermediate_models/step_generate_hardware.onnx"
[ -f "$M" ] && [ -f build_front.yaml ] && [ -d FINN_TMP ] || { say "restitch: no front half to go on from"; exit 3; }
# seconds that the front half had taken when it came to the stitching
f=$(python3 - output/build_dataflow.log <<'EOF'
import re, sys
from datetime import datetime as T
t = [(T.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), l) for l in open(sys.argv[1], errors="replace") if (m := re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", l))]
s = [a for a, l in t if "Running step: step_create_stitched_ip" in l]
print(int((s[0] - t[0][0]).total_seconds()) if s else -1)
EOF
)
[ "$f" -gt 0 ] || { say "restitch: the front half had not come to the stitching"; exit 3; }
cp -p output/build_dataflow.log build_dataflow_front_1.log; rm -f result.txt front.txt
start=$(date +%s); say "stitching again, all files added first"
taskset -c "${FRONT_CORES:-6-19}" finn build build_front.yaml "$M" --build-path "$D/FINN_TMP" -n 4 --batch --start step_create_stitched_ip > console_stitch.log 2>&1; rc=$?
t=$(( $(date +%s) - start + f )); say "front half exit $rc, stitching $(( t - f )) s"
if [ $rc -ne 0 ] || [ ! -f output/intermediate_models/step_create_stitched_ip.onnx ]; then echo "$rc $t" > result.txt; exit 4; fi
echo "0 $t" > front.txt  # only now, since the output check (check_rtl/queue4.sh) starts on this file
for u in "$@"; do while systemctl --user is-active -q "$u"; do sleep 30; done; done
exec 9> /mnt/data6/finn_plus_work/paper_builds/back.lock; flock 9; say "has the lock of the back halves"
systemctl --user set-property --runtime "$U.service" MemoryMax=38G
while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 28 ]; do sleep 30; done
cp -p output/build_dataflow.log build_dataflow_front.log; b=$(date +%s); say "back half"
taskset -c 12-19 finn build build.yaml "$D/output/intermediate_models/step_create_stitched_ip.onnx" --build-path "$D/FINN_TMP" -n 3 --batch --start step_out_of_context_synthesis > console_back.log 2>&1; rc=$?
echo "$rc $(( $(date +%s) - b + t ))" > result.txt; say "back half exit $rc"
