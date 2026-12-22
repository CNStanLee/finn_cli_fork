#!/bin/bash
# X23 (2026-12-16 21:50): as X22 (delay of the constant adders counted), and the constant adders and negations merged into the adders next to them
# (da_codegen._merge_constant_adders, branch feature/constant-add-delay). Two at a time.
# usage: systemd-run --user --unit=x9-merge --collect -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
cd /mnt/data6/finn_plus_work/ladder/x23; echo "x23 start $(date "+%F %T")" >> run.log
one() { n=$1; m=$2; c=$3; p=$4; d=${n}_${m}_$c; ../../latency/synth_pw.sh $d/syn net_core clk $d/files.txt $p > $d/syn.log 2>&1
  u() { grep -E "^\| CLB $1" $d/syn/util.rpt | head -1 | awk -F"|" '{print $3}' | tr -d " "; }
  echo "$n $m cutoff $c period $p: $(grep "^$n $m $c:" gen.log | awk '{print $NF}') cycles, LUT $(u LUTs) FF $(u Registers) WNS $(cat $d/syn/wns.txt)" >> run.log; }
export -f one
xargs -P 2 -L 1 /mnt/data6/finn_plus_work/scratch/memgate.sh 15 bash -c 'one "$@"' _ < points.txt
echo "x23 done $(date "+%F %T")" >> run.log
