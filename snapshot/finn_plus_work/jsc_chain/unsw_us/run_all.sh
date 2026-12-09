#!/bin/bash
W=/mnt/data6/finn_plus_work/jsc_chain/unsw_us
run() { systemd-run --user --scope --unit=unsw-us-$1 -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 $W/run_one.sh $1 >> $W/all.log 2>&1; }
set -- nz15s1 nz20s1 nz10s1 nz15s2 dense nz20 nz35 nz10s2 nz20s2 nz50
while [ $# -gt 0 ]; do run $1 & [ -n "$2" ] && run $2 & [ -n "$3" ] && run $3 & wait; shift 3 2>/dev/null || shift $#; done
echo "all done $(date -Is)" >> $W/all.log
