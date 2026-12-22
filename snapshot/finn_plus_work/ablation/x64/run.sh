#!/bin/bash
# Copyright (C) 2026, Changhong Li
# X64 (2026-12-22): four dense units of ResNet-18 at PE 4 x SIMD 576 with DSP multipliers, one after the other. Unit x64-dsp.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
T=/mnt/data6/finn_plus_work/worktrees/x63; export PYTHONPATH="$T/src:$T:$T/finn_xsi"; O=/mnt/data6/finn_plus_work/ablation/x64; cd $O; echo "start $(date "+%F %T")" >> run.log
for q in "576 64 4 576 rtl dsp" "2304 256 4 576 rtl dsp" "4608 512 4 576 rtl dsp" "1152 128 4 576 rtl dsp" "2304 256 4 576 hls lut"; do
  set -- $q; n=mw$1_mh$2_pe$3_simd$4_$5_$6; [ -f $n.json ] && continue
  POINT="{\"mw\": $1, \"mh\": $2, \"pe\": $3, \"simd\": $4, \"impl\": \"$5\", \"res\": \"$6\", \"out\": \"$O/$n.json\"}" finn run synth_dense.py --build-path $O/build_$n --skip-dep-update --batch > $n.log 2>&1
  echo "$n: exit $? $(date "+%F %T")" >> run.log
done; echo "done $(date "+%F %T")" >> run.log
