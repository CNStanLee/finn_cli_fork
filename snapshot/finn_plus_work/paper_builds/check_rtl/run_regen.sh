#!/bin/bash
# run_regen.sh <build> <source tree>
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/$2; export PYTHONPATH="$root/src:$root:$root/finn_xsi"
/mnt/data6/prj/finn_cli_fork/.venv/bin/python /mnt/data6/finn_plus_work/paper_builds/check_rtl/regen_data.py /mnt/data6/finn_plus_work/paper_builds/$1
