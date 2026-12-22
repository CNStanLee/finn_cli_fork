#!/bin/bash
# usage: run_gen_ref20.sh <build>...   references of the first 20 test images, for the RTL output checks (paper_builds/check_rtl); like run_gen_ref.sh without the QONNX model
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/paper-run; export PYTHONPATH="$root/src:$root:$root/finn_xsi" WORKERS=2
cd /mnt/data6/finn_plus_work/board_power/u55c/scripts
for b in "$@"; do /mnt/data6/prj/finn_cli_fork/.venv/bin/python gen_ref.py "$b" - 20 > ../logs/gen_ref_$b.log 2>&1; echo "$b (20 images) rc=$?" >> ../logs/gen_ref.rc; done
