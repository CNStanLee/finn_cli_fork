#!/bin/bash
# which learning rate for the 2 bit weights: chosen by the held-out tenth of the training file, with the dense and the lane 1:4 model
cd /mnt/data6/finn_plus_work/accuracy/pattern_unsw || exit 2; PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
for w in 0 0.0003 0.001 0.003; do for s in 0 1; do echo "dense 1 1 regrow $w $s"; echo "lane 1 4 regrow $w $s"; done; echo "lane 1 4 nz $w 0"; done |
  xargs -P 3 -L 1 bash -c 'f=$PWD/runs/$0_$1of$2_$3_w$4_s$5.json; [ -f $f ] || '$PY' -I one.py $f "$0" "$@" >> pilot.log 2>> err.log'
echo "done $(date "+%F %T")" >> pilot.log
