#!/bin/bash
# usage: synth_all.sh <points file> <parallel jobs>
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/threshold
run_point() {
  name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())['name'])")
  mkdir -p "synth/$name"
  start=$(date +%s)
  POINT="$1" finn run synth_point.py --build-path "/mnt/data6/finn_plus_work/threshold/synth/$name/tmp" -n 2 --skip-dep-update --batch > "synth/$name/console.log" 2>&1
  echo "$name: exit $? after $(( $(date +%s) - start ))s"
}
export -f run_point
xargs -P "$2" -d '\n' -I{} bash -c 'run_point "$1"' _ {} < "$1"
