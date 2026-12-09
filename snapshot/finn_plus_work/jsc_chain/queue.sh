#!/bin/bash
# Fig. 2 ladder queue (HiPEAC, 2026-12-09): DA chains of the other five models one after the other, and their HLS
# (unstructured, no DA) chains two at a time. Each job in its own scope (10 GB, cores 6-19, nice 19).
J=/mnt/data6/finn_plus_work/jsc_chain
NETS="u4_a4_s95_i7 d1w6_a4_s93_i8 u4g_a4_s90_i8 d2w6_a4_s90_i8 d2w8_a4_s85_i8"
run() { (cd $J/$1 && systemd-run --user --scope --unit=jsc-chain-$1-$2 -q -p MemoryMax=10G -p MemorySwapMax=0 \
        taskset -c 6-19 nice -n 19 ../run_chain.sh $1 $2 > run_$2.out 2>&1; cat run_$2.out >> $J/queue.log); }
( for n in $NETS; do run $n da; done ) &
( set -- $NETS; while [ $# -gt 0 ]; do run $1 uns & [ -n "$2" ] && run $2 uns & wait; shift; shift; done ) &
wait
echo "queue done $(date -Is)" >> $J/queue.log
