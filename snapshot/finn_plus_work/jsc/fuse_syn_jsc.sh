#!/bin/bash
# HiPEAC Fig. 2, JSC "+ layer fusion" bar (2026-12-08): the 74.78% model (L_d1w8g_a4_s90) fused into one graph and left
# to synthesis (constant-weight logic, gen.py --mode syn, register after every layer), RTL simulation on 2000 test
# vectors, place and route at 5 ns, like the UNSW-NB15 "fused, synthesised" design.
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
n=L_d1w8g_a4_s90; d=hw/${n}_syn5
python gen.py nets/$n.npz $d --mode syn --regs 0,1,2,3 > $d.gen.log 2>&1 && python sim.py nets/$n.npz $d > $d.sim.log 2>&1
python3 -c "import json;i=json.load(open('$d/info.json'));print('$n syn5', i['latency_cycles'], i.get('sim_latency'), i.get('sim_errors'))"
/mnt/data6/finn_plus_work/latency/synth_pw.sh syn/${n}_syn5 top clk $d/files.txt 5.0
