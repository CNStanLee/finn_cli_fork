#!/bin/bash
cd /mnt/data6/finn_plus_work/accuracy/unsw/unstructured
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx
for f in 20 35 50; do
  $PY -I ../../nm_finetune_unsw.py unsw_nz$f.onnx $D unsw_nz${f}_ft.onnx --epochs 30 --lr 0.003 --kd 0.5 --balanced > ft_nz$f.log 2>&1 &
done
wait
echo done > ft2.done
