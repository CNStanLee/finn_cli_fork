#!/bin/bash
# usage: systemd-run --user --scope -p MemoryMax=28G -p MemorySwapMax=0 queue.sh
# Two lanes under one memory limit: out-of-context synthesis two at a time, and the sweeps
# two at a time (the large matrices one at a time, after the others).
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/threshold

synth_lane() {
  run_point() {
    name=$(echo "$1" | python3 -c "import sys,json;print(json.loads(sys.stdin.read())['name'])")
    mkdir -p "synth/$name"
    start=$(date +%s)
    POINT="$1" finn run synth_point.py --build-path "/mnt/data6/finn_plus_work/threshold/synth/$name/tmp" -n 2 --skip-dep-update --batch > "synth/$name/console.log" 2>&1
    echo "$name: exit $? after $(( $(date +%s) - start ))s"
  }
  export -f run_point
  xargs -P 2 -d '\n' -I{} bash -c 'run_point "$1"' _ {} < synth/points_todo.txt >> synth/run.log 2>&1
  echo "synth lane done" >> queue.log
}

sweep_lane() {
  # every weight memory in the cheaper RAM type (out4), and the dead-row pattern (out)
  {
    for size in "64 64" "256 64" "256 256" "1024 256"; do
      echo "sweep4.py out4 $size 2 auto random"
      echo "sweep4.py out4 $size 4 auto random"
      echo "sweep4.py out4 $size 4 hls random"
    done
    for size in "256 256" "1024 256" "600 64"; do
      echo "sweep3.py out $size 2 auto dead40"
      echo "sweep3.py out $size 4 auto dead40"
    done
    echo "sweep3.py out 600 64 2 auto random"
  } | grep -v "out4 256 256 4 auto random" | xargs -P 2 -L 1 bash -c 'python $0 $2 $3 $4 --impl $5 --pattern $6 > $1/$2x$3_w$4_$5_$6.jsonl 2> $1/$2x$3_w$4_$5_$6.log; echo "done $0 $2x$3 w$4 $5 $6 rc=$?"' >> queue.log 2>&1
  echo "small sweeps done" >> queue.log
  # large matrices: one at a time, fewer sparsities, smaller adder graphs only
  export SPARSITIES=0.5,0.7,0.8,0.85,0.9,0.925,0.95,0.975 DA_MAX_NONZEROS=30000
  for cfg in "512 512 2" "512 512 4" "4608 512 2" "4608 512 4"; do
    set -- $cfg
    python sweep3b.py $1 $2 $3 --impl auto --pattern random > out/$1x$2_w$3_auto_random.jsonl 2> out/$1x$2_w$3_auto_random.log
    echo "done sweep3b.py $1x$2 w$3 auto random rc=$?" >> queue.log
  done
  echo "sweep lane done" >> queue.log
}

: > queue.log
synth_lane &
sweep_lane &
wait
echo "queue done" >> queue.log
