#!/bin/bash
# X12 (2026-12-16): straight-line sparse code with one multiply-accumulate per nonzero, next to the adder graph: separates what the missing loops
# give from what the adder graph gives. JSC 20,000 inputs, UNSW-NB15 1,000. Two at a time, three tries (Clava needs the network).
# usage: systemd-run --user --unit=x12-mac --collect -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x12_mac.sh
B=/mnt/data6/finn_plus_work; export O=$B/cpu_offload; set +u; source $B/env.sh >/dev/null 2>&1
cd $O/riscv; mkdir -p mac; echo "start $(date "+%F %T")" >> mac/run.log
one() { n=$1; N=20000; [[ $n == N_* ]] && N=1000; python emit_mac.py $O/kernels $n mac > mac/$n.log 2>&1 || { echo "$n emit failed" >> mac/run.log; return; }
  for k in 1 2 3; do ./run_rv_unsw.sh M_$n ${n}_mac $N > mac/$n.log 2>&1; rc=$?; echo "rc $rc" >> mac/$n.log; [ $rc = 0 ] && break; done; echo "$n rc $rc $(date "+%F %T")" >> mac/run.log; }
export -f one
printf "%s\n" L_d1w8g_a4_s90 u4_a4_s90_i8 u4_a4_s50_i6 d1w8_a4_s85_i8 u4_a4_s97_i8 N_h64_w2a2_s95 N_h64_w4a3_s98 D_w8a4_dense | xargs -P 2 -I{} bash -c 'one {}'
echo "done $(date "+%F %T")" >> mac/run.log
