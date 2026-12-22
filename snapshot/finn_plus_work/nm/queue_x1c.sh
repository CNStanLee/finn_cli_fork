#!/bin/bash
# X1 third batch (2026-12-15): other sizes. 64x64 at 16 cycles, 2304x256 at 2304 and 4608x512 at 9216 cycles (dense, lane 1:4 and
# 1:8 with short indices); 256x256 and 1024x256: lane 2:8, adjacent 1:4 and unstructured 75% forced onto the sparse unit.
# usage: systemd-run --user --unit=x1c-ops --collect -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./queue_x1c.sh
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/nm
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
run_point() {
  name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())[\"name\"])")
  script=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read()).get(\"script\",\"synth_lane.py\"))")
  mkdir -p "x1c/$name"
  start=$(date +%s)
  POINT="$1" finn run "$script" --build-path "/mnt/data6/finn_plus_work/nm/x1c/$name/tmp" -n 2 --skip-dep-update --batch > "x1c/$name/console.log" 2>&1
  echo "$name: exit $? after $(( $(date +%s) - start ))s"
}
export -f run_point
xargs -P 3 -d "\n" -I{} bash -c "run_point \"\$1\"" _ {} < x1c/points.txt > x1c/run.log 2>&1
echo "queue_x1c done" >> x1c/run.log
