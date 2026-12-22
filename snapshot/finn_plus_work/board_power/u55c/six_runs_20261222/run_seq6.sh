#!/bin/bash
# six runs, 180 s idle between; a guard trip skips further designs, but the closing null run is still made
cd "$(dirname "$0")"; stop=0; first=1
for p in r18_null r18_finn r18_ours r18_lr12k r18_dense12k r18_null; do
  [ $stop = 1 ] && [ $p != r18_null ] && { echo "=== $p skipped"; continue; }
  [ $first = 1 ] || sleep 180; first=0
  echo "=== $p $(date -u +%T)"; ./run_u55c_guard.sh $p; rc=$?; echo "=== $p exit $rc $(date -u +%T)"
  [ $rc = 0 ] || stop=1
done
echo "=== ALL DONE $(date -u +%T) stop=$stop"; exit $stop
