#!/bin/bash
cd /mnt/data6/finn_plus_work/accuracy/unsw/unstructured
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx
for f in 10 15 20; do for sd in 1 2; do
  $PY -I ../../nm_finetune_unsw.py unsw_nz${f}s$sd.onnx $D unsw_nz${f}s${sd}_ft.onnx --epochs 30 --lr 0.003 --kd 0.5 --balanced > ft_nz${f}s$sd.log 2>&1 &
done; done
wait
