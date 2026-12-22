#!/bin/bash
# X12 second network (2026-12-16): UNSW-NB15 MLPs (593-64-64-64-1, 46,080+ weights) on the PicoRV32: dense C, textbook CSR,
# tuned CSR and the adder graph, 1,000 test inputs (593 words each: 4 MB of simulated memory hold no more), 8 KB stack.
# A failed Clava start (it downloads its resources) is repeated up to three times.
# usage: systemd-run --user --unit=x12-unsw --collect -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x12_unsw.sh
B=/mnt/data6/finn_plus_work; export O=$B/cpu_offload
set +u; source $B/env.sh >/dev/null 2>&1
cd $O/riscv || exit 2
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
mkdir -p unsw
prep() { n=$1; { python $O/make_kernels_unsw.py $n $O/kernels --n 1000 && python $O/emit_c_lut.py $O/kernels/$n --int32 \
  && python emit_csr_wide.py $O/kernels $n csr && python emit_csr_wide.py $O/kernels $n csrp; echo "rc $?"; } > unsw/$n.prep.log 2>&1; echo "$n prep $(tail -1 unsw/$n.prep.log)" >> unsw/run.log; }
one() { for k in 1 2 3; do ./run_rv_unsw.sh U_$1 $1 1000 > unsw/$1.log 2>&1; rc=$?; echo "rc $rc" >> unsw/$1.log; [ $rc = 0 ] && break; done
  echo "$1: rc $rc (try $k) $(date "+%F %T")" >> unsw/run.log; }
export -f one
NETS="N_h64_w2a2_s95 N_h64_w2a2_s98 N_h64_w4a3_s95 N_h64_w4a3_s98"
echo "start $(date "+%F %T")" >> unsw/run.log
for n in $NETS; do prep $n; done
{ for n in $NETS; do echo ${n}_csrp; echo ${n}_csr; done; echo N_h64_w2a2_s95; } | xargs -P 2 -I{} bash -c 'one {}'
echo "done $(date "+%F %T")" >> unsw/run.log
