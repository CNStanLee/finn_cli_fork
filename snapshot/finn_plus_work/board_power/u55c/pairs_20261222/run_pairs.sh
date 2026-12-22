#!/bin/bash
# null; then (design, null at once) x 4 with 600 s idle (null loaded) between pairs. A guard trip ends the designs, its null is still run.
cd "$(dirname "$0")"; export PAD=2; F=results/pairs_$(date -u +%Y%m%dT%H%M%S).lst
one() { echo "=== $1 $(date -u +%T)"; ./run_u55c_guard.sh $1; rc=$?; echo "=== $1 exit $rc $(date -u +%T)"; b=$(ls -t results/$1_*.log | head -1); echo "${b%.log}" >> $F; return $rc; }
one r18_null || exit 1; stop=0; n=0
for d in r18_finn r18_ours r18_lr12k r18_dense12k; do
  [ $stop = 1 ] && { echo "=== $d skipped"; continue; }
  [ $n = 0 ] || { echo "idle 600 s, null loaded"; sleep 600; }; n=1
  one $d || stop=1
  one r18_null || stop=1
done
echo "=== ALL DONE $(date -u +%T) stop=$stop"; python3 -I pair_stats.py $(cat $F); exit $stop
