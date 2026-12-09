#!/bin/bash
# HiPEAC Fig. 2 DSE (2026-12-08): the RadioML transformer at two more targets, dense and lane-aligned 1:4 (weights of
# the chosen ft4 fine-tune, export_ft4), as build_dense / build_1of4_ft were built (no node-by-node verification).
# Starts when the two ft4 rebuilds (97.6k, 195k) have finished; two builds at a time, 14G each.
R=/mnt/data6/finn_plus_work/pareto/rml
A=/mnt/data6/finn_plus_work/accuracy/rml
for d in build_1of4_ft4 build_1of4_195k_ft4; do until [ -f $R/$d/result.txt ]; do sleep 300; done; done
M=$A/export_ft4/outputs/radioml/streamlined.onnx
mk() {  # name, from, target, model
  d=$R/$1; mkdir -p $d
  python3 -c "
s = open('$R/$2/build.yaml').read()
s = s[:s.index('verify_steps:')] if 'verify_steps:' in s else s
import re; s = re.sub(r'(?m)^target_fps: .*$', 'target_fps: $3', s)
open('$d/build.yaml', 'w').write(s)"
  echo $4 > $d/model_path.txt
  echo "HiPEAC Fig. 2 DSE, build.yaml of $2 at target $3; queue_dse_1208.sh" > $d/note.txt
}
mk build_dense_48k build_dense 48800 $(cat $R/build_dense/model_path.txt)
mk build_dense_24k build_dense 24400 $(cat $R/build_dense/model_path.txt)
mk build_1of4_ft4_48k build_1of4_ft4 48800 $M
mk build_1of4_ft4_24k build_1of4_ft4 24400 $M
run() { systemd-run --user --scope --unit=rml-dse-$1 -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c $2 nice -n 19 \
          env FINN_WORKERS=2 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $R/$3 /mnt/data6/finn_plus_work/worktrees/paper-rml2; }
(run d48 6-11 build_dense_48k; run d24 6-11 build_dense_24k) &
(run s48 12-17 build_1of4_ft4_48k; run s24 12-17 build_1of4_ft4_24k) &
wait
echo "dse builds done $(date '+%F %T')"
