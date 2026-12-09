#!/bin/bash
# Replaces the tail of resume_after_switch.sh (stopped 2026-12-08 21:13 while unsw-timing2 ran, so that the timing
# builds stay alone): after unsw-timing2 (hybrid@100000, hybrid@1000000) -> dense@1000000 alone (unsw-timing3);
# hybrid@10000 alone follows by itself (unsw-timing4, run_hybrid10k.sh), then the JSC place-and-route queue
# (jsc-c2-syn). The RadioML 195k rebuild waits for the new fine-tunes (ft4_*).
B=/mnt/data6/finn_plus_work
T=$B/ablation/timing/unsw-nm
R=$B/pareto/rml
ok() { [ -f "$1/result.txt" ] && [ "$(cut -d' ' -f1 "$1/result.txt")" = 0 ]; }
until [ -f $T/hybrid@1000000/result.txt ] && ! systemctl --user is-active --quiet unsw-timing2.scope; do sleep 60; done
if ! ok $T/dense@1000000; then
  echo "dense 1M timing start $(date '+%F %T')"
  systemd-run --user --scope --unit=unsw-timing3 -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-17 nice -n 19 $T/run_dense1m.sh
fi
# RadioML 195k rebuild: started by hand once the new 1:4 fine-tunes (ft4_*) have finished and a model is chosen
echo "queue done $(date '+%F %T')"
