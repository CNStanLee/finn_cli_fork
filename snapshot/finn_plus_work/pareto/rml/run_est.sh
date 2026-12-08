#!/bin/bash
cd /mnt/data6/finn_plus_work/pareto/rml
for v in dense 1of4; do /mnt/data6/finn_plus_work/paper_builds/run_build.sh $PWD/est_${v}_97600 /mnt/data6/finn_plus_work/worktrees/transformer-sparse & done
wait
