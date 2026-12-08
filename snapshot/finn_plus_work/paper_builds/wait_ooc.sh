#!/bin/bash
# Exit with one line when an OOC rerun finishes, logs an error, or its scope goes above 18 GB.
# Writes the memory of both scopes every minute to mem_ooc.log.
P=/mnt/data6/finn_plus_work/paper_builds
while true; do
  line="$(date +%H:%M)"
  for b in r18_dense r18_1of4; do
    u=r18-${b#r18_}-ooc2.scope
    mem=$(( $(systemctl --user show -p MemoryCurrent --value $u 2>/dev/null | grep -E '^[0-9]+$' || echo 0) / 1048576 ))
    line="$line $b=${mem}MB"
    [ -f $P/$b/result.txt ] && [ ! -f $P/$b/.seen_ooc_done ] && { touch $P/$b/.seen_ooc_done; echo "$b finished: $(cat $P/$b/result.txt)"; exit 0; }
    grep -qE "ERROR|Traceback" $P/$b/output/build_dataflow.log 2>/dev/null && [ ! -f $P/$b/.seen_ooc_err ] && { touch $P/$b/.seen_ooc_err; echo "$b error: $(grep -E 'ERROR|Traceback' $P/$b/output/build_dataflow.log | head -2)"; exit 0; }
    [ $mem -gt 18000 ] && [ ! -f $P/$b/.seen_ooc_mem ] && { touch $P/$b/.seen_ooc_mem; echo "$b memory ${mem} MB"; exit 0; }
  done
  echo "$line $(free -g | awk 'NR==2{print "avail=" $7 "G"}')" >> $P/mem_ooc.log
  sleep 60
done
