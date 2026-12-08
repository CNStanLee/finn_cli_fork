#!/bin/bash
# Flow estimates of the RadioML transformer, dense and 1:4, from 97.6k to 240k FPS (ZCU104), on paper-rml2
cd /mnt/data6/finn_plus_work/pareto/rml/est_sweep
xargs -P 3 -I{} /mnt/data6/finn_plus_work/paper_builds/run_build.sh {} /mnt/data6/finn_plus_work/worktrees/paper-rml2 < runs.txt > run.log 2>&1
echo done >> run.log
