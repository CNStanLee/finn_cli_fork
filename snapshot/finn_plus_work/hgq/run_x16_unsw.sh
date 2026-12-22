#!/bin/bash
# X16 on UNSW-NB15 (2026-12-16), after x16-front: the HGQ models with the solver options of our backend, 3 stages at 5 ns; then the per-layer
# models (jsc/nets/N_*) that have no 5 ns point yet. Two at a time.
# usage: systemd-run --user --unit=x16-unsw --collect -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x16_unsw.sh
B=/mnt/data6/finn_plus_work; set +u; source $B/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd $B/hgq; while systemctl --user is-active -q x16-front.service; do sleep 15; done
echo "x16 unsw start $(date "+%F %T")" >> x16/run.log
one() { n=$1; python hgq_hw2.py picks/$n.keras x16/${n}_da3 --data unsw --variant finn --stages 3 > x16/${n}_da3.log 2>&1; echo "$n da3 rc $? $(tail -1 x16/${n}_da3.log | cut -c1-420)" >> x16/run.log; }
export -f one
printf "%s\n" uc495 uc810 uc1111 uc1391 uc2864 uc5127 uf481 uf1457 uf2261 ug649 ug853 ug1222 ug2286 uh565 uh1215 uh2955 | xargs -P 2 -I{} bash -c 'one {}'
for f in $B/jsc/nets/N_h*.npz; do n=$(basename $f .npz); [ -f $B/jsc/syn/${n}_da3/wns.txt ] || $B/jsc/hw_eval.sh $n "da3;--mode da --stages 3"; done >> x16/run.log 2>&1
echo "x16 unsw done $(date "+%F %T")" >> x16/run.log
