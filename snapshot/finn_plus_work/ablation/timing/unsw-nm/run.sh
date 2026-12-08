#!/bin/bash
# Design time of the UNSW-NB15 rows of Table II: same build.yaml as accuracy/unsw/builds, without verification
# or RTL simulation, one build at a time with nothing else running: node-connected simulations that share cores
# with Vivado crawl (the layer processes yield on every wait), which made the 12-07 runs useless.
cd /mnt/data6/finn_plus_work/ablation/timing/unsw-nm
export FINN_WORKERS=2
xargs -P 1 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/paper-rml < runs.txt > run.log 2>&1
echo "all done" >> run.log
