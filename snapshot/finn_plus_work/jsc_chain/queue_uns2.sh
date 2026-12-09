#!/bin/bash
# HLS (unstructured, no DA) chains of the other five models, one at a time (16 GB each)
J=/mnt/data6/finn_plus_work/jsc_chain
for n in u4_a4_s95_i7 d1w6_a4_s93_i8 u4g_a4_s90_i8 d2w6_a4_s90_i8 d2w8_a4_s85_i8; do
  (cd $J/$n && systemd-run --user --scope --unit=jsc-uns2-$n -q -p MemoryMax=16G -p MemorySwapMax=0 \
     taskset -c 6-19 nice -n 19 ../run_uns2.sh $n > run_uns.out 2>&1; cat run_uns.out >> $J/queue.log)
done
echo "uns2 queue done $(date -Is)" >> $J/queue.log
