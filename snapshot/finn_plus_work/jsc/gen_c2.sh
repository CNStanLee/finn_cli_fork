#!/bin/bash
# Deep-pipeline variants of the five JSC designs of Table IV (2026-12-08): alkaid latency cutoff from the clock
# period (da_codegen.latency_cutoff_from_clk: 0.85 per ns), RTL simulation on 2000 test vectors. Place and route
# separately (synth_c2.sh), after the Table II timing builds, which must run alone.
# usage: gen_c2.sh PERIOD_NS TAG NET...
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
p=$1; tag=$2; shift 2
cut=$(python3 -c "print(max(1.0, 0.85 * $p))")
for n in "$@"; do
  d=hw/${n}_$tag
  python gen.py nets/$n.npz $d --mode da --cutoff $cut > $d.gen.log 2>&1 && python sim.py nets/$n.npz $d > $d.sim.log 2>&1
  python3 -c "import json;i=json.load(open('$d/info.json'));print('$n', i['stages'], i['latency_cycles'], i.get('sim_latency'), i.get('sim_errors'), i['matches_numpy'])"
done
