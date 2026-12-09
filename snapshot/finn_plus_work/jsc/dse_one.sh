#!/bin/bash
# one JSC design for the HiPEAC Fig. 2 DSE (2026-12-08): $1 = net, $2 = da3 (3 stages, 5 ns) or dac2 (cutoff 1.7, 2 ns)
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
n=$1; v=$2; d=hw/${n}_$v
[ -f syn/${n}_$v/wns.txt ] && exit 0
if [ $v = da3 ]; then args="--mode da --stages 3"; per=5.0; else args="--mode da --cutoff 1.7"; per=2.0; fi
python gen.py nets/$n.npz $d $args > $d.gen.log 2>&1 && python sim.py nets/$n.npz $d > $d.sim.log 2>&1 && \
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn/${n}_$v top clk $d/files.txt $per > $d.syn.log 2>&1
echo "$n $v $(python3 -c "import json;i=json.load(open('$d/info.json'));print(i.get('sim_errors'), i.get('sim_latency'))" 2>/dev/null) $(cat syn/${n}_$v/wns.txt 2>/dev/null)"
