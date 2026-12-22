#!/bin/bash
# X22 (2026-12-16): delay budget per pipeline stage once the constant adders of the activations have their delay (branch feature/constant-add-delay):
# fused cores of three networks (gen.py), place and route at 2 ns and 5 ns, old = delay of the constant adders ignored, as until now.
# usage: systemd-run --user --unit=x9-cadd --collect -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
while systemctl --user is-active -q x9-flow19.service; do sleep 20; done
cd /mnt/data6/finn_plus_work/ladder/x22; echo "x22 start $(date "+%F %T")" >> run.log
while read n m c p; do d=${n}_${m}_$c; ../../latency/synth_pw.sh $d/syn net_core clk $d/files.txt $p > $d/syn.log 2>&1
  u() { grep -E "^\| CLB $1" $d/syn/util.rpt | head -1 | awk -F"|" '{print $3}' | tr -d " "; }
  echo "$n $m cutoff $c period $p: $(grep "^$n $m $c:" gen.log | awk '{print $NF}') cycles, LUT $(u LUTs) FF $(u Registers) WNS $(cat $d/syn/wns.txt)" >> run.log; done < points.txt
echo "x22 done $(date "+%F %T")" >> run.log
