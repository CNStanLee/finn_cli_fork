#!/bin/bash
# Design time of the dense 1M FPS row of Table II, timed alone like the other rows (same build.yaml as
# dense@100000 apart from the target). Runs after run.sh (unit unsw-timing2) has finished.
cd /mnt/data6/finn_plus_work/ablation/timing/unsw-nm
export FINN_WORKERS=2
/mnt/data6/finn_plus_work/paper_builds/run_build.sh /mnt/data6/finn_plus_work/ablation/timing/unsw-nm/dense@1000000 /mnt/data6/finn_plus_work/worktrees/paper-rml >> run_dense1m.log 2>&1
