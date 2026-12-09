#!/bin/bash
# 2026-12-08: 2:8 with the new recipe (dropout 0.1, SR-STE, frozen activation scales), so that the HiPEAC claim
# "2:8 ends where 1:4 does" compares the two patterns under the same recipe. Starts when the two ft4 1:4 runs have
# finished (the GPU then holds only the dense control of post_ft4.sh).
A=/mnt/data6/finn_plus_work/accuracy/rml
for r in ft4_1of4_do0.1 ft4_1of4_srste_do0.1; do until [ -f $A/$r/result.txt ]; do sleep 60; done; done
sleep 120
mkdir -p $A/ft4_2of8_srste_do0.1
systemd-run --user --scope --unit=rml-ft4-2of8 -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 18-19 nice -n 19 \
    $A/run2.sh $A/ft4_2of8_srste_do0.1 --prune 2:8 --epochs 40 --lr 5e-4 --wd 1e-5 --kd 0.5 --freeze-act-scales --dropout 0.1 --srste 2e-4 --mask-freeze 0.75
