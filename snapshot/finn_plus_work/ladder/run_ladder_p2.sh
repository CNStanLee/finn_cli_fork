#!/bin/bash
# X2 (2026-12-16): levels L3 to L7 of the stepwise ablation on five trained networks: generate, RTL simulation on 2000
# test vectors against the integer network, place and route at 2 ns (cutoff 1.7) on the ZCU104 (with vectorless power). Two at a time.
# usage: systemd-run --user --unit=x2-ladder --collect -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_ladder.sh "NETS" "LEVELS" [nosyn]
B=/mnt/data6/finn_plus_work
cd $B/ladder || exit 2
set +u; source $B/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
export NOSYN=$3
one() {
  n=$1; l=$2; d=hw_p2/${n}_$l
  python gen_ladder.py $B/jsc/nets/$n.npz $d $l --cutoff 1.7 > $d.gen.log 2>&1 || { echo "$n $l: GENERATION FAILED"; return; }
  python $B/jsc/sim.py $B/jsc/nets/$n.npz $d > $d.sim.log 2>&1 || { echo "$n $l: SIMULATION FAILED"; return; }
  python3 -c "
import json;i=json.load(open('$d/info.json'))
print('$n $l: cost', i.get('cost'), 'latency', i['latency_cycles'], 'sim latency', i.get('sim_latency'), 'sim errors', i.get('sim_errors'), 'numpy', i.get('matches_numpy'))"
  python3 -c "
import json,sys;i=json.load(open('$d/info.json'));sys.exit(not(i['sim_errors']==0 and i['sim_checked']>=1900 and i['sim_latency']==i['latency_cycles']))" || { echo "$n $l: ERRORS IN SIMULATION, no place and route"; return; }
  [ -n "$NOSYN" ] || $B/latency/synth_pw.sh syn_p2/${n}_$l top clk $d/files.txt 2.0
}
export -f one; export B
mkdir -p hw_p2 syn_p2
echo "ladder start $(date "+%F %T") [$1] [$2] $3" >> run_p2.log
for n in $1; do for l in $2; do echo "$n $l"; done; done | xargs -P 2 -L 1 bash -c 'one $0 $1' >> run_p2.log 2>&1
echo "ladder done $(date "+%F %T")" >> run_p2.log
