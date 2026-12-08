#!/bin/bash
# Estimate-only ResNet-18 builds for the fixed-device comparison, four at a time.
# usage: systemd-run --user --scope --unit=r18-fixdev -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_all.sh
cd /mnt/data6/finn_plus_work/pareto/fixdev
export FINN_WORKERS=1
xargs -P 4 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/paper-run2 < runs_wide2.txt > run_wide2.log 2>&1
echo "all done" >> run_wide2.log
