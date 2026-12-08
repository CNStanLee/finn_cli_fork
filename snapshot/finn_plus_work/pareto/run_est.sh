#!/bin/bash
# Dense estimate-only builds at several throughput targets, two at a time.
cd /mnt/data6/finn_plus_work/pareto
export FINN_WORKERS=2
B=/mnt/data6/finn_plus_work/baselines/run_one.sh
S=/mnt/data6/prj/finn_cli_fork/src
grep resnet18 runs.txt | while read r; do $B $PWD/est/$r $S; done > log_a.txt 2>&1 &
grep -v resnet18 runs.txt | while read r; do $B $PWD/est/$r $S; done > log_b.txt 2>&1
wait
echo done > est.done
