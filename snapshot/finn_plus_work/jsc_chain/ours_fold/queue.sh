#!/bin/bash
# FlowSparse folded designs of three JSC models at the 0.2 and 2 MFPS targets of the FINN builds (HiPEAC Fig. 2, 2026-12-09)
W=/mnt/data6/finn_plus_work/jsc_chain/ours_fold
run() { n=$(echo "$1" | tr '@_' '--'); systemd-run --user --scope --unit=jscours-$n -q -p MemoryMax=8G -p MemorySwapMax=0 \
          taskset -c 6-19 nice -n 19 env FINN_WORKERS=1 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $W/$1 /mnt/data6/prj/finn_cli_fork >> $W/queue.log 2>&1; }
for d in L_d1w8g_a4_s90@200000 u4_a4_s95_i7@200000 d2w8_a4_s85_i8@200000 L_d1w8g_a4_s90@2000000 u4_a4_s95_i7@2000000 d2w8_a4_s85_i8@2000000; do run $d & done
wait
echo "queue done $(date -Is)" >> $W/queue.log
