#!/bin/bash
# usage: hw_eval.sh NAME "VARIANT;gen args" ...   e.g. hw_eval.sh net1 "da3;--mode da --stages 3" "syn;--mode syn"
# For every variant: generate, simulate on 2000 test vectors, place and route at 5 ns. Two at a time.
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
name=$1; shift
one() {
  v=${1%%;*}; g=${1#*;}; d=hw/${name}_$v
  python gen.py nets/$name.npz $d $g > $d.gen.log 2>&1
  python sim.py nets/$name.npz $d > $d.sim.log 2>&1
  /mnt/data6/finn_plus_work/latency/synth.sh syn/${name}_$v top clk $d/files.txt 5.0 > $d.syn.log 2>&1
}
mkdir -p hw syn
i=0
for spec in "$@"; do
  one "$spec" &
  i=$((i+1)); if [ $((i % 2)) -eq 0 ]; then wait; fi
done
wait
echo done
