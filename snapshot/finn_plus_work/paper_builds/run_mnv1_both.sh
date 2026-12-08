#!/bin/bash
# MobileNet-V1 (W4A4, ImageNet), dense and 1:4 + short index, U55C, ~500 FPS, up to OOC synthesis.
# Both in one scope (shared memory cap); 2 workers each for the per-node simulation build
# (needs feature/simbuild-available-memory, merged into run/paper-mnv1 = worktrees/paper-run2).
export FINN_WORKERS=2
T=/mnt/data6/finn_plus_work/worktrees/paper-run2
P=/mnt/data6/finn_plus_work/paper_builds
$P/run_build.sh $P/mnv1_dense $T &
sleep 120   # stagger the IP generation of the two builds
$P/run_build.sh $P/mnv1_1of4 $T &
wait
