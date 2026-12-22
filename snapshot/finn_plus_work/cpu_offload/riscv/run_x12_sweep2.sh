#!/bin/bash
# X12 sparsity sweep (2026-12-16): tuned CSR loops (csrp) and the adder graph on the PicoRV32 for JSC networks of the same
# size (16-64-32-32-5) from 50% to 97% zeros, all 20,000 test inputs. Two at a time. D_w8a4_dense and L_d1w8g_a4_s90 were
# measured in x12_csr.log; dense C takes 155k cycles whatever the weights are.
# usage: systemd-run --user --unit=x12-sweep --collect -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x12_sweep.sh
B=/mnt/data6/finn_plus_work; O=$B/cpu_offload
set +u; source $B/env.sh >/dev/null 2>&1
cd $O/riscv || exit 2
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork O
mkdir -p sweep
one() {
  n=$1; l=sweep/$n.log; grep -qs "^rc 0" $l && return 0
  { echo "=== $n $(date "+%F %T")"
    python $O/make_kernels.py $n $O/kernels && python $O/emit_c.py $O/kernels/$n --int32 \
      && python $O/riscv/emit_csr.py $O/kernels $n csrp && ./run_rv_lock.sh S_$n ${n}_csrp 20000; echo "rc $?"; } > $l 2>&1
  echo "$n: $(tail -1 $l) $(date "+%F %T")" >> sweep/run.log
}
export -f one
echo "sweep start $(date "+%F %T")" >> sweep/run.log
printf "%s\n" u4_a4_s50_i6 u4_a4_s70_i6 u4_a4_s85_i8 u4_a4_s90_i8 u4_a4_s93_i8 u4_a4_s95_i8 u4_a4_s97_i8 \
  d1w8_a4_s85_i8 d1w8_a4_s90_i8 d1w8_a4_s93_i8 | xargs -P 2 -I{} bash -c 'one {}'
echo "sweep done $(date "+%F %T")" >> sweep/run.log
