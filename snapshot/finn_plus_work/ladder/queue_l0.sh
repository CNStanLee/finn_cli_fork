#!/bin/bash
# X2 (2026-12-16): level L0 (FINN HLS chain, fully unrolled, constant weights) of the two UNSW-NB15 networks, one after the
# other, after the short queues. The pretrained UNSW model took 8 h for this step.
# usage: systemd-run --user --unit=x2-l0 --collect -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./queue_l0.sh
cd /mnt/data6/finn_plus_work/ladder || exit 2
sleep 5
while systemctl --user is-active -q x2-ladder.service || systemctl --user is-active -q x2-chain.service || systemctl --user is-active -q x9-fused.service; do sleep 30; done
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base
export PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
for n in N_h64_w2a2_s95 N_h64_w4a3_s95; do echo "$n L0 start $(date "+%F %T")"; ./run_uns_chain.sh $n; done >> l0.log 2>&1
echo "l0 done $(date "+%F %T")" >> l0.log
