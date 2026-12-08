#!/bin/bash
# Dense and lane-aligned 1:4/1:8 (short indices) at two more sizes, three at a time.
# usage: systemd-run --user --scope --unit=lane-short -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./queue_short.sh
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/nm
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
run_point() {
  name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())['name'])")
  mkdir -p "sizes/$name"
  start=$(date +%s)
  POINT="$1" finn run synth_lane.py --build-path "/mnt/data6/finn_plus_work/nm/sizes/$name/tmp" -n 2 --skip-dep-update --batch > "sizes/$name/console.log" 2>&1
  echo "$name: exit $? after $(( $(date +%s) - start ))s"
}
export -f run_point
xargs -P 3 -d '\n' -I{} bash -c 'run_point "$1"' _ {} < sizes/points.txt > sizes/run.log 2>&1
echo "queue_sizes done" >> sizes/run.log
