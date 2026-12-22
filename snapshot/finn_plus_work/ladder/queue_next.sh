#!/bin/bash
# after x16-front and x9-fused: fusion by the flow on five networks, then the ladder at a 2 ns clock
# usage: systemd-run --user --unit=x2-next --collect -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./queue_next.sh
cd /mnt/data6/finn_plus_work/ladder || exit 2
while systemctl --user is-active -q x9-fused.service || systemctl --user is-active -q x2-chain.service; do sleep 20; done
./run_flow_fused.sh
while systemctl --user is-active -q x16-front.service; do sleep 20; done
./run_ladder_p2.sh "L_d1w8g_a4_s90 u4g_a4_s90_i8 N_h64_w2a2_s95 N_h64_w4a3_s95 d2w8_a4_s85_i8" "L3 L5 L7"
