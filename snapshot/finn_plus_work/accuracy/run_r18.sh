#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/accuracy
python3 eval_r18.py /mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx > r18_dense.log 2>&1
python3 eval_r18.py /mnt/data6/finn_plus_work/pareto/check/resnet18_1of4.onnx > r18_1of4.log 2>&1
grep RESULT r18_dense.log r18_1of4.log
