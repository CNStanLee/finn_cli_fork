#!/bin/bash
# RadioML transformer, ZCU104, about 97.6k FPS: dense and lane-aligned 1:4, to OOC place and route.
cd /mnt/data6/finn_plus_work/pareto/rml
export FINN_WORKERS=4
for v in dense 1of4; do /mnt/data6/finn_plus_work/paper_builds/run_build.sh $PWD/build_$v /mnt/data6/finn_plus_work/worktrees/paper-rml & done
wait
echo "all done" >> builds.done
