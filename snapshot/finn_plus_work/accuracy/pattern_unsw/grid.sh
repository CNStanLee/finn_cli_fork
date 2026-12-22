#!/bin/bash
# X10 on UNSW-NB15 (2026-12-17): three patterns, four N:M, ten seeds, two learning rates of the 2 bit weights. The pilot did not decide between the rates: the held-out tenth scatters by one point
# between seeds, so both are run and both are reported; the test file was not used to choose.
cd /mnt/data6/finn_plus_work/accuracy/pattern_unsw || exit 2; PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
echo "start $(date "+%F %T")" >> grid.log
for s in 0 1 2 3 4 5 6 7 8 9; do for w in 0.003 0.0003; do echo "dense 1 1 regrow $w $s"; for r in "1 4" "2 4" "2 8" "1 8"; do for p in lane adj unstr; do echo "$p $r regrow $w $s"; done; done; done; done |
  xargs -P 3 -L 1 bash -c 'f=$PWD/runs/$0_$1of$2_$3_w$4_s$5.json; [ -f $f ] || '$PY' -I one.py $f "$0" "$@" >> grid.log 2>> err.log'
echo "done $(date "+%F %T")" >> grid.log
