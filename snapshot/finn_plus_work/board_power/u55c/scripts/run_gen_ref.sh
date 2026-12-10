#!/bin/bash
# usage: run_gen_ref.sh <build> <qonnx model>   (WORKERS in the environment)
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/paper-run; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
cd /mnt/data6/finn_plus_work/board_power/u55c/scripts
/mnt/data6/prj/finn_cli_fork/.venv/bin/python gen_ref.py "$1" "$2" > ../logs/gen_ref_$1.log 2>&1; echo "$1 rc=$?" >> ../logs/gen_ref.rc
