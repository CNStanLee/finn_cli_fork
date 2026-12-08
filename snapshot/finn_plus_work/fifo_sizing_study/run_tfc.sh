#!/bin/bash
# TFC FIFO sizing: throttled initial simulation without the search, then the default search.
# Through the finn CLI with the fifosim-throttle worktree (its own finn_xsi first on the path).
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
W=/mnt/data6/finn_plus_work/worktrees/fifosim-throttle
export PYTHONPATH="$W/src:$W:$W/finn_xsi"
S=/mnt/data6/finn_plus_work/fifo_sizing_study
for v in throttled_peak search; do
  d=$S/tfc/$v
  python $S/tfc_compare.py prepare $d $v > $S/tfc_$v.log 2>&1 || { echo "$v prepare failed"; continue; }
  cd $d
  start=$(date +%s)
  finn build build.yaml model.onnx --build-path $d/FINN_TMP -n 1 --batch >> $S/tfc_$v.log 2>&1
  echo "$? $(( $(date +%s) - start ))" > result.txt
  python $S/tfc_compare.py summarize $d $v >> $S/tfc_$v.log 2>&1
  echo "$v: $(cat result.txt)"
done
