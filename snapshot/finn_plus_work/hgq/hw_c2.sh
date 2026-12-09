#!/bin/bash
# HGQ + da4ml rows of Table IV at the same 2 ns target and pipelining rule as the deep-pipeline designs of this work
# (latency cutoff 0.85 * 2.0 = 1.7). Generation and RTL simulation only (--nosyn); place and route by synth_c2.sh.
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
cd /mnt/data6/finn_plus_work/hgq
for n in "$@"; do
  python hgq_hw2.py picks/$n.keras hw/${n}_c2 --data jsc --variant da4ml --cutoff 1.7 --nosyn > hw/${n}_c2.log 2>&1
  python3 -c "import json;i=json.load(open('hw/${n}_c2/info.json'));print('$n', i['accuracy'], i['stages'], i.get('sim_latency'), i.get('sim_errors'), i['matches_keras'])"
done
