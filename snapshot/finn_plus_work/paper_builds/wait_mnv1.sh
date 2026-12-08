#!/bin/bash
# Exit with one line at the next milestone of the MobileNet-V1 builds (each reported once, marker files
# .seen_*): worker count of the per-node simulation build, FIFO validation passed, OOC synthesis
# started, an error, a build finished, or the shared scope above 26 GB. Memory goes to mem_mnv1.log.
P=/mnt/data6/finn_plus_work/paper_builds
once() { [ -f "$P/$1/.seen_$2" ] && return 1; touch "$P/$1/.seen_$2"; }
while true; do
  mem=$(( $(systemctl --user show -p MemoryCurrent --value mnv1-builds.scope 2>/dev/null | grep -E '^[0-9]+$' || echo 0) / 1048576 ))
  echo "$(date +%H:%M) mnv1-builds=${mem}MB $(free -g | awk 'NR==2{print "avail=" $7 "G"}')" >> $P/mem_mnv1.log
  [ $mem -gt 26000 ] && once mnv1_dense mem && { echo "mnv1-builds scope at ${mem} MB"; exit 0; }
  for b in mnv1_dense mnv1_1of4; do
    L=$P/$b/output/build_dataflow.log
    [ -f $P/$b/result.txt ] && once $b done && { echo "$b finished: $(cat $P/$b/result.txt)"; exit 0; }
    [ -f $L ] || continue
    w=$(grep -o "Using [0-9]* workers ([0-9]* GiB of memory available)" $L | head -1)
    [ -n "$w" ] && once $b workers && { echo "$b: BuildSimulation $w"; exit 0; }
    grep -q "Final validation simulation passed" $L && once $b valid && { echo "$b: FIFO validation passed"; exit 0; }
    grep -q "Running step: step_out_of_context_synthesis" $L && once $b ooc && { echo "$b: OOC synthesis started"; exit 0; }
    grep -qE "ERROR|Traceback|FINNUserError|timed out" $L && once $b err && { echo "$b: error: $(grep -E 'ERROR|Traceback|FINNUserError|timed out' $L | tail -2)"; exit 0; }
  done
  sleep 60
done
