#!/bin/bash
# rerun of dense_ablation.sh one Vivado run at a time (2026-12-09: three at once were killed by the 16G limit)
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
n=D_w8a4_dense
for spec in "syn5 5.0" "da3 5.0" "dac2 2.0"; do
  set -- $spec; v=$1; per=$2
  /mnt/data6/finn_plus_work/latency/synth_pw.sh syn/${n}_$v top clk hw/${n}_$v/files.txt $per > hw/${n}_$v.syn.log 2>&1
  echo "$n $v $(cat syn/${n}_$v/wns.txt 2>/dev/null) $(date '+%T')"
done
echo done
