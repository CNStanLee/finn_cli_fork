#!/bin/bash
# usage: systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 queue2.sh
# The second prototype batch three at a time, then FINN syntheses of the sparse core with
# lane-wise N:M masks two at a time.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/nm
./batch.sh batch2.txt 3 > batch2.log 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
run_point() {
  name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())['name'])")
  mkdir -p "lane/$name"
  start=$(date +%s)
  POINT="$1" finn run synth_lane.py --build-path "/mnt/data6/finn_plus_work/nm/lane/$name/tmp" -n 2 --skip-dep-update --batch > "lane/$name/console.log" 2>&1
  echo "$name: exit $? after $(( $(date +%s) - start ))s"
}
export -f run_point
xargs -P 2 -d '\n' -I{} bash -c 'run_point "$1"' _ {} < lane/points.txt > lane/run.log 2>&1
echo "queue2 done" >> batch2.log
