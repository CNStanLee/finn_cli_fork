#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X48 (2026-12-21): the conventional N:M pattern (groups of neighbouring inputs, stride 1) on the sparse unit with reordered inputs, same layers as x1b
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/nm; T=/mnt/data6/finn_plus_work/worktrees/x41
export PYTHONPATH=$T/src:$T:$T/finn_xsi
run_point() {
  name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())[\"name\"])")
  mkdir -p "x48/$name"
  start=$(date +%s)
  POINT="$1" finn run synth_lane_reorder.py --build-path "/mnt/data6/finn_plus_work/nm/x48/$name/tmp" -n 2 --skip-dep-update --batch > "x48/$name/console.log" 2>&1
  echo "$name: exit $? after $(( $(date +%s) - start ))s"
}
export -f run_point
xargs -P 2 -d "\n" -I{} bash -c "run_point \"\$1\"" _ {} < x48/points.txt > x48/run.log 2>&1
echo "queue_x48 done" >> x48/run.log
