#!/bin/bash
# ONNX-level N:M fine-tuning of ResNet-18 (CIFAR-100), 1:4 then 1:8, on the GPU.
cd /mnt/data6/finn_plus_work/accuracy
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
$PY -I nm_finetune.py /mnt/data6/finn_plus_work/pareto/check/resnet18_1of4.onnx $D /mnt/data6/finn_plus_work/accuracy/resnet18_1of4_ft.onnx --epochs 30 > ft_1of4.log 2>&1
$PY -I nm_finetune.py /mnt/data6/finn_plus_work/pareto/check/resnet18_1of8.onnx $D /mnt/data6/finn_plus_work/accuracy/resnet18_1of8_ft.onnx --epochs 30 > ft_1of8.log 2>&1
echo done >> ft_1of8.log
