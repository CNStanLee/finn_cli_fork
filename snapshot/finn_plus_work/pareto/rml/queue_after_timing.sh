#!/bin/bash
# Queue after the Table II timing builds (unit unsw-timing2):
#  1. time the dense 1M FPS row alone (unit unsw-timing3), which run.sh does not cover;
#  2. rebuild the 1:4 RadioML design at 195k FPS from the fine-tuned weights (export_ft3, 66.76%), so that Table VI
#     uses the same model as Table V. Same build.yaml as build_1of4_195k; MemoryMax 24G and one worker (the attention
#     synthesis peaks at 9.7 GB at this target).
R=/mnt/data6/finn_plus_work/pareto/rml
T=/mnt/data6/finn_plus_work/ablation/timing/unsw-nm
until grep -q "all done" $T/run.log 2>/dev/null && ! systemctl --user is-active --quiet unsw-timing2.scope; do sleep 120; done
echo "dense 1M timing start $(date '+%F %T')"
systemd-run --user --scope --unit=unsw-timing3 -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 $T/run_dense1m.sh
echo "dense 1M timing end $(date '+%F %T') $(cat $T/dense@1000000/result.txt)"
d=$R/build_1of4_195k_ft; mkdir -p $d
cp $R/build_1of4_195k/build.yaml $d/build.yaml
echo /mnt/data6/finn_plus_work/accuracy/rml/export_ft3/outputs/radioml/streamlined.onnx > $d/model_path.txt
echo "ft3_1of4_lr5e-4 (export_ft3), target 195k; queued 12-08 after the timing builds" > $d/note.txt
echo "build start $(date '+%F %T')"
systemd-run --user --scope --unit=rml-1of4-195k-ft -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 \
    env FINN_WORKERS=1 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $d /mnt/data6/finn_plus_work/worktrees/paper-rml2
echo "build end $(date '+%F %T') $(cat $d/result.txt)"
