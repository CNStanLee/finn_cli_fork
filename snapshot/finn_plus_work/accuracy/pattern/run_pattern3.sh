#!/bin/bash
# 2026-12-17 06:15: seed 2 of the three patterns (lane, adj and unstr), after run_pattern2.sh, because the order of lane and adj changed between seeds 0 and 1. Otherwise run_pattern2.sh: unstructured seed 0 ran out of GPU memory at 20:24, because a job of the user's other project
# (SpLLMFPGA, queue under flock exp/gpu.lock) started within the same seconds. The other queue keeps its priority: a training still waits for five
# idle minutes, then takes the lock only if it is free (else it waits again), looks at the GPU once more, and holds the lock until it is done.
# A failed training is tried again, three times at most. Keep the unit name: the other queue leaves idle windows while acc-pattern.service runs.
# usage: systemd-run --user --unit=acc-pattern --collect -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
cd /mnt/data6/finn_plus_work/accuracy/pattern || exit 2
PY=/home/changhong/anaconda3/envs/py312brevitas/bin/python
D=/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx
LOCK=/mnt/data6/playground/SpLLMFPGA/exp/gpu.lock
free_gpu() { local u m; IFS=', ' read -r u m <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"; [ "${u:-100}" -lt 20 ] && [ "${m:-99999}" -lt 4000 ]; }
idle() { local c=0; while [ $c -lt 10 ]; do if free_gpu; then c=$((c + 1)); else c=0; fi; sleep 30; done; }
echo "start 3 $(date "+%F %T")" >> run.log
for r in "lane 2" "adj 2" "unstr 2"; do set -- $r; try=1
  while [ $try -le 3 ]; do idle
    exec 9< "$LOCK" || { echo "no lock file, stopped" >> run.log; exit 3; }
    if ! flock -n 9 || ! free_gpu; then exec 9<&-; continue; fi
    $PY -I ../nm_finetune.py $PWD/r18_$1_1of4.onnx $D $PWD/r18_$1_1of4_s$2_ft.onnx --epochs 30 --seed $2 > ft_$1_s$2.log 2>&1; rc=$?
    exec 9<&-; echo "$1 seed $2 try $try: rc $rc $(tail -1 ft_$1_s$2.log | cut -c1-90) $(date "+%F %T")" >> run.log
    [ $rc = 0 ] && break; try=$((try + 1)); done
done
echo "done $(date "+%F %T")" >> run.log
