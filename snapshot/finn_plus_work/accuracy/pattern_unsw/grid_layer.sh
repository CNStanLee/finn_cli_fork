#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X49 (2026-12-21): which layer makes the conventional pattern lose on UNSW-NB15, 1:4, ten seeds, two learning rates
cd /mnt/data6/finn_plus_work/accuracy/pattern_unsw || exit 2; PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python; mkdir -p runs_layer
echo "start $(date "+%F %T")" >> grid_layer.log
for s in 0 1 2 3 4 5 6 7 8 9; do for w in 0.003 0.0003; do for p in adjfirst adjhidden adjperm; do echo "$p 1 4 regrow $w $s"; done; done; done |
  xargs -P 4 -L 1 bash -c 'f=$PWD/runs_layer/$0_$1of$2_$3_w$4_s$5.json; [ -f $f ] || '$PY' -I one_layer.py $f "$0" "$@" >> grid_layer.log 2>> err_layer.log'
echo "done $(date "+%F %T")" >> grid_layer.log
