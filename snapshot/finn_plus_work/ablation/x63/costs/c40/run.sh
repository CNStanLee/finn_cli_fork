#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; T=/mnt/data6/finn_plus_work/worktrees/x63; export PYTHONPATH=$T/src:$T:$T/finn_xsi OMP_NUM_THREADS=2
cd /mnt/data6/finn_plus_work/ablation/x63/costs/c40
for s in lane0 lane1 lane2; do python3 stage_costs_target.py /mnt/data6/finn_plus_work/ablation/x46/real_nm_$s@1000000/output/intermediate_models/step_specialize_layers.onnx xczu7ev-ffvc1156-2-e 80 unsw_$s.json 40 > unsw_$s.log 2>&1; done; echo finished
