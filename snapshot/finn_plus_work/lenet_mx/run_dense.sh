#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: dense 4-bit LeNet-5 (hgq/runs/MXD) through the dense flow at the three targets of the mixed one: pick the
# checkpoint with the best validation accuracy, export, build to out-of-context place and route, two at a time.
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
set -u
while systemctl --user is-active -q lenet-dense-train3; do sleep 20; done
grep -q 'final val_acc' /mnt/data6/finn_plus_work/hgq/runs/MXD.log || { echo "training did not finish"; exit 1; }
cd /mnt/data6/finn_plus_work/lenet_mx; T=/mnt/data6/finn_plus_work/worktrees/x42; R=/mnt/data6/finn_plus_work/paper_builds/run_build.sh
if [ ! -f exp_dense/export_report.json ]; then
  ck=$(ls /mnt/data6/finn_plus_work/hgq/runs/MXD/*.keras | sed -E 's/.*-acc([0-9.]+)-ebops([0-9]+).*/\1 \2 &/' | sort -k1,1nr -k2,2n | head -1 | cut -d' ' -f3)
  echo "checkpoint $ck"
  ( set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; export PYTHONPATH=$T/src:$T; python3 export_finn.py "$ck" exp_dense ) || { echo "export failed"; exit 1; }
fi
mkdir -p full_dense; ( set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; python3 make_builds_dense.py exp_dense full_dense/mxd_ step_out_of_context_synthesis 1000 10000 190000 ) || exit 1
cd full_dense
FINN_WORKERS=2 $R $PWD/mxd_190000 $T &
FINN_WORKERS=2 $R $PWD/mxd_10000 $T &
wait
FINN_WORKERS=2 $R $PWD/mxd_1000 $T
echo all done
