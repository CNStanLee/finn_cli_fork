#!/bin/bash
# FINN folded design space of three JSC models (HiPEAC Fig. 2, 2026-12-09): 9 builds, three at a time
W=/mnt/data6/finn_plus_work/jsc_chain/finn_fold
run() { n=$(echo "$1" | tr '@_' '--'); systemd-run --user --scope --unit=jscfinn-$n -q -p MemoryMax=10G -p MemorySwapMax=0 \
          taskset -c 6-19 nice -n 19 env FINN_WORKERS=2 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $W/$1 /mnt/data6/prj/finn_cli_fork >> $W/queue.log 2>&1; }
for f in 20000000 2000000 200000; do
  run L_d1w8g_a4_s90@$f & run u4_a4_s95_i7@$f & run d2w8_a4_s85_i8@$f & wait
done
echo "queue done $(date -Is)" >> $W/queue.log
