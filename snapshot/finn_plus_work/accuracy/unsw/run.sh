#!/bin/bash
cd /mnt/data6/finn_plus_work/accuracy/unsw
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx
R="--epochs 30 --lr 0.003 --kd 0.5 --balanced"
$PY -I ../nm_finetune_unsw.py unsw_1of4.onnx $D unsw_1of4_ft.onnx $R > ft_1of4.log 2>&1
$PY -I ../nm_finetune_unsw.py $D $D unsw_dense_ft.onnx $R > ft_dense.log 2>&1
