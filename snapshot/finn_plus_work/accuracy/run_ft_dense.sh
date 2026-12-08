#!/bin/bash
# Control: the dense ResNet-18 fine-tuned with the same recipe as the N:M models (no mask).
cd /mnt/data6/finn_plus_work/accuracy
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
$PY -I nm_finetune.py $D $D /mnt/data6/finn_plus_work/accuracy/resnet18_dense_ft.onnx --epochs 30 > ft_dense.log 2>&1
echo done >> ft_dense.log
