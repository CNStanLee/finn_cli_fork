#!/bin/bash
cd /mnt/data6/finn_plus_work/accuracy/unsw/builds
export FINN_WORKERS=2
xargs -P 2 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/paper-run2 < runs.txt > run.log 2>&1
echo "all done" >> run.log
