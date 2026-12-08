#!/bin/bash
# Exit with one line at the next milestone of a ResNet build: FIFO sizing passed, synthesis started,
# an error, or the build finished. Each milestone is reported once (marker files .seen_*).
P=/mnt/data6/finn_plus_work/paper_builds
once() { [ -f "$P/$1/.seen_$2" ] && return 1; touch "$P/$1/.seen_$2"; }
while true; do
  for b in r18_dense r18_1of4; do
    L=$P/$b/output/build_dataflow.log
    [ -f $P/$b/result.txt ] && once $b done && { echo "$b finished: $(cat $P/$b/result.txt)"; exit 0; }
    [ -f $L ] || continue
    grep -q "Final validation simulation passed" $L && once $b valid && { echo "$b: FIFO validation passed"; exit 0; }
    grep -q "Running step: step_out_of_context_synthesis" $L && once $b ooc && { echo "$b: stitched IP done, OOC synthesis started"; exit 0; }
    grep -qE "ERROR|Traceback|FINNUserError|timed out" $L && once $b err && { echo "$b: error: $(grep -E 'ERROR|Traceback|FINNUserError|timed out' $L | tail -2)"; exit 0; }
  done
  sleep 60
done
