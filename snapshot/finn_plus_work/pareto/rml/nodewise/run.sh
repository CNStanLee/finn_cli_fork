#!/bin/bash
# usage: run.sh dense|1of4   node-wise comparison of a RadioML build, in nodewise/run_<b>/ (console.log, result.txt)
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/paper-rml2
export PYTHONPATH="$root/src:$root:$root/finn_xsi"
# the finn CLI adds the simulator kernel of Vivado to the library path; plain python does not
export LD_LIBRARY_PATH="$XILINX_VIVADO/lib/lnx64.o:$LD_LIBRARY_PATH"
d=/mnt/data6/finn_plus_work/pareto/rml/nodewise/run_$1${SCRIPT:+_$SCRIPT}
mkdir -p $d/tmp && cd $d || exit 2
export FINN_BUILD_DIR=$d/tmp
start=$(date +%s)
python /mnt/data6/finn_plus_work/pareto/rml/nodewise/${SCRIPT:-nodewise}.py /mnt/data6/finn_plus_work/pareto/rml/build_$1 $d/${SCRIPT:-nodewise}.txt > console.log 2>&1
echo "$? $(( $(date +%s) - start ))" > result.txt
