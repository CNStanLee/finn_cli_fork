#!/bin/bash
# HiPEAC Fig. 2 (2026-12-09): ablation steps on the JSC baseline model that is not trained for the toolchain, the dense
# W8A4 model D_w8a4_dense (76.75%): fused and synthesised (syn5, 5 ns), fused DA graph at 5 ns (da3) and 2 ns (dac2).
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
n=D_w8a4_dense
one() {
  v=$1; args=$2; per=$3; d=hw/${n}_$v
  python gen.py nets/$n.npz $d $args > $d.gen.log 2>&1 && python sim.py nets/$n.npz $d > $d.sim.log 2>&1 && \
  /mnt/data6/finn_plus_work/latency/synth_pw.sh syn/${n}_$v top clk $d/files.txt $per > $d.syn.log 2>&1
  echo "$n $v $(python3 -c "import json;i=json.load(open('$d/info.json'));print(i.get('sim_errors'), i.get('sim_latency'))" 2>/dev/null) $(cat syn/${n}_$v/wns.txt 2>/dev/null) $(date '+%T')"
}
one syn5 "--mode syn --regs 0,1,2,3" 5.0 &
one da3 "--mode da --stages 3" 5.0 &
one dac2 "--mode da --cutoff 1.7" 2.0 &
wait
echo done
