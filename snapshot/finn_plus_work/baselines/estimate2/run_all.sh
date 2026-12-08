#!/bin/bash
cd /mnt/data6/finn_plus_work/baselines/estimate2
B=/mnt/data6/finn_plus_work/baselines/run_one.sh
S=/mnt/data6/prj/finn_cli_fork/src
export FINN_WORKERS=2
( $B $PWD/transformer-radioml $S; $B $PWD/transformer-vision $S; $B $PWD/transformer-language $S ) > log_tr.txt 2>&1 &
$B $PWD/resnet50-w1a2 $S > log_r50.txt 2>&1
wait
echo done > all.done
