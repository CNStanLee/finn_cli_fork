#!/bin/bash
# fine-tune the four unstructured-pruned models with the recipe of unsw_dense_ft (30 epochs, lr 0.003, KD 0.5, balanced)
cd /mnt/data6/finn_plus_work/accuracy/unsw/unstructured
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx
for s in 50 70 80 90; do
  $PY -I ../../nm_finetune_unsw.py unsw_us$s.onnx $D unsw_us${s}_ft.onnx --epochs 30 --lr 0.003 --kd 0.5 --balanced > ft_us$s.log 2>&1 &
done
wait
echo done > ft.done
