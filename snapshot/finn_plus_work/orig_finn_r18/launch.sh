#!/bin/bash
# One build run of the original FINN flow in docker.
# usage: launch.sh <run-name> <mem-GB> <num-workers> <stop_step|none> [start_step]
# outputs: runs/<run-name>/{console.log,result.txt,output/,FINN_TMP/}
W=/mnt/data6/finn_plus_work/orig_finn_r18
name="$1"; mem="$2"; workers="$3"; stop="$4"; startstep="$5"
R=$W/runs/$name
mkdir -p "$R"
start=$(date +%s)
echo "launch $(date -Is) mem=${mem}G workers=$workers stop=$stop start_step=$startstep" >> "$R/launch.txt"
"$W/run_docker.sh" "origfinn-$name" "$mem" "$workers" "$R/FINN_TMP" \
  python "$W/flow/build_r18.py" "$R/output" "$stop" $startstep > "$R/console.log" 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > "$R/result.txt"
echo "done $(date -Is) rc=$rc" >> "$R/launch.txt"
