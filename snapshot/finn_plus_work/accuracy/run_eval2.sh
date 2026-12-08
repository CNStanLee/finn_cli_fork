#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/accuracy
python3 eval_r18.py /mnt/data6/finn_plus_work/accuracy/resnet18_1of8_ft.onnx > r18_1of8_ft_qonnx.log 2>&1 &
python3 eval_r18.py /mnt/data6/finn_plus_work/accuracy/resnet18_dense_ft.onnx > r18_dense_ft_qonnx.log 2>&1 &
wait
