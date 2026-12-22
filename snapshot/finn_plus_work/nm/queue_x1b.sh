#!/bin/bash
# X1 second batch (2026-12-15): adjacent N:M and unstructured masks forced onto the sparse unit at the dense throughput (cheapest folding within 64 cycles, no resource check). Starts when x1a-ops has finished.
# unstructured masks at 50% and 75% on the same folded unit. Two points at a time.
# usage: systemd-run --user --unit=x1a-ops --collect -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 6-9 nice -n 19 ./queue_x1a.sh
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/nm
while systemctl --user is-active -q x1a-ops; do sleep 20; done
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
run_point() {
  name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())[\"name\"])")
  mkdir -p "x1b/$name"
  start=$(date +%s)
  POINT="$1" finn run synth_lane_force.py --build-path "/mnt/data6/finn_plus_work/nm/x1b/$name/tmp" -n 2 --skip-dep-update --batch > "x1b/$name/console.log" 2>&1
  echo "$name: exit $? after $(( $(date +%s) - start ))s"
}
export -f run_point
xargs -P 2 -d "\n" -I{} bash -c "run_point \"\$1\"" _ {} < x1b/points.txt > x1b/run.log 2>&1
echo "queue_x1b done" >> x1b/run.log
