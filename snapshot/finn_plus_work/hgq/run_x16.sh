#!/bin/bash
# X16 (2026-12-16): the JSC models with per-weight bit widths (HGQ) through the solver options of our backend (--variant finn), as the
# per-layer models of jsc/ have them; until now they had the da4ml options. 3 stages at 5 ns and cutoff 1.7 at 2 ns, plus the
# two per-layer frontier models that had no 5 ns point. Two at a time.
# usage: systemd-run --user --unit=x16-front --collect -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x16.sh
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd $B/hgq; mkdir -p x16
echo "x16 start $(date "+%F %T")" >> x16/run.log
one() { n=$1; v=$2; if [ $v = da3 ]; then o="--stages 3"; else o="--cutoff 1.7 --period 2.0"; fi
  python hgq_hw2.py picks/$n.keras x16/${n}_$v --data jsc --variant finn $o > x16/${n}_$v.log 2>&1; echo "$n $v rc $? $(tail -1 x16/${n}_$v.log | cut -c1-420)" >> x16/run.log; }
export -f one
for v in da3 c2; do for n in f7476 f7516 f7555 h7551 f7597 h7596 a9k f7620; do echo $n $v; done; done | xargs -P 2 -L 1 bash -c 'one $0 $1'
for n in d2w6_a4_s85_i8 d2w8_a4_s85_i8; do $B/jsc/hw_eval.sh $n "da3;--mode da --stages 3"; done >> x16/run.log 2>&1
echo "x16 done $(date "+%F %T")" >> x16/run.log
