#!/bin/bash
# Exit with one line at the next milestone of the dense RTL ResNet-18 build (each reported once, marker
# files .seen_*): worker count of the per-node simulation build, FIFO validation passed, OOC synthesis
# started, an error, the build finished, or its scope above 20 GB. Memory goes to mem_r18rtl.log.
P=/mnt/data6/finn_plus_work/paper_builds
once() { [ -f "$P/$1/.seen_$2" ] && return 1; touch "$P/$1/.seen_$2"; }
b=r18_dense_rtl
while true; do
  mem=$(( $(systemctl --user show -p MemoryCurrent --value r18-dense-rtl.scope 2>/dev/null | grep -E '^[0-9]+$' || echo 0) / 1048576 ))
  echo "$(date +%H:%M) r18-dense-rtl=${mem}MB $(free -g | awk 'NR==2{print "avail=" $7 "G"}')" >> $P/mem_r18rtl.log
  [ $mem -gt 20000 ] && once $b mem && { echo "r18-dense-rtl scope at ${mem} MB"; exit 0; }
  L=$P/$b/output/build_dataflow.log
  [ -f $P/$b/result.txt ] && once $b done && { echo "$b finished: $(cat $P/$b/result.txt)"; exit 0; }
  if [ -f $L ]; then
    w=$(grep -o "Using [0-9]* workers ([0-9]* GiB of memory available)" $L | head -1)
    [ -n "$w" ] && once $b workers && { echo "$b: BuildSimulation $w"; exit 0; }
    grep -q "Final validation simulation passed" $L && once $b valid && { echo "$b: FIFO validation passed"; exit 0; }
    grep -q "Running step: step_out_of_context_synthesis" $L && once $b ooc && { echo "$b: OOC synthesis started"; exit 0; }
    grep -qE "ERROR|Traceback|FINNUserError|timed out" $L && once $b err && { echo "$b: error: $(grep -E 'ERROR|Traceback|FINNUserError|timed out' $L | tail -2)"; exit 0; }
  fi
  sleep 60
done
