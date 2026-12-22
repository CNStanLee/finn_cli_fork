#!/bin/bash
# X12 (2026-12-16): CSR loop kernels (textbook and pointer-walked) next to the adder graph, all 20,000 JSC inputs.
cd /mnt/data6/finn_plus_work/cpu_offload/riscv
: > x12_csr.log
for p in "Lcsr L_d1w8g_a4_s90_csr" "Lcsrp L_d1w8g_a4_s90_csrp" "Dcsr D_w8a4_dense_csr" "Dcsrp D_w8a4_dense_csrp"; do
  set -- $p
  echo "=== $1 $2 $(date "+%F %T")" >> x12_csr.log
  ./run_rv.sh $1 $2 20000 >> x12_csr.log 2>&1 || echo "FAILED rc $?" >> x12_csr.log
done
echo "x12 csr done $(date "+%F %T")" >> x12_csr.log
