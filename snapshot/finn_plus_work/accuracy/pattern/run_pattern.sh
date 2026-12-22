#!/bin/bash
# ResNet-18 (CIFAR-100) fine-tuned with three patterns at 75% zeros, recipe of ../run_ft.sh (30 epochs), seeds 0 and 1. The GPU belongs to
# whoever uses it: a run starts only after the GPU has been idle (under 20% busy, under 4 GB in use) for five minutes.
# usage: systemd-run --user --unit=acc-pattern --collect -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_pattern.sh
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
idle() { local c=0; while [ $c -lt 10 ]; do IFS=', ' read -r u m <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"
  if [ "$u" -lt 20 ] && [ "$m" -lt 4000 ]; then c=$((c + 1)); else c=0; fi; sleep 30; done; }
echo "start $(date "+%F %T")" >> run.log
for r in "adj 0" "unstr 0" "lane 1" "adj 1" "unstr 1"; do set -- $r; idle
  $PY -I ../nm_finetune.py $PWD/r18_$1_1of4.onnx $D $PWD/r18_$1_1of4_s$2_ft.onnx --epochs 30 --seed $2 > ft_$1_s$2.log 2>&1
  echo "$1 seed $2: rc $? $(tail -1 ft_$1_s$2.log | cut -c1-90) $(date "+%F %T")" >> run.log
done
echo "done $(date "+%F %T")" >> run.log
