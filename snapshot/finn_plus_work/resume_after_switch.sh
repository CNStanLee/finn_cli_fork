#!/bin/bash
# Resume the queue that a system switch on 2026-12-08 interrupted; safe to run whether or not a job finished.
# Order: Table II timing builds without a result (alone) -> dense 1M timing (alone) -> RadioML 1:4 195k rebuild from
# the fine-tuned weights. Each build script removes its own output and FINN_TMP before it starts.
B=/mnt/data6/finn_plus_work
T=$B/ablation/timing/unsw-nm
R=$B/pareto/rml
ok() { [ -f "$1/result.txt" ] && [ "$(cut -d' ' -f1 "$1/result.txt")" = 0 ]; }
: > $T/runs_resume.txt
for d in dense@10000 dense@100000 hybrid@100000 hybrid@1000000; do ok $T/$d || echo $T/$d >> $T/runs_resume.txt; done
if [ -s $T/runs_resume.txt ]; then
  echo "timing resume start $(date '+%F %T'): $(wc -l < $T/runs_resume.txt) builds"
  systemd-run --user --scope --unit=unsw-timing2 -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-17 nice -n 19 \
    bash -c "cd $T && export FINN_WORKERS=2 && xargs -P 1 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/paper-rml < runs_resume.txt >> run.log 2>&1"
fi
grep -q "all done" $T/run.log || echo "all done" >> $T/run.log
if ! ok $T/dense@1000000; then
  echo "dense 1M timing start $(date '+%F %T')"
  systemd-run --user --scope --unit=unsw-timing3 -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-17 nice -n 19 $T/run_dense1m.sh
fi
d=$R/build_1of4_195k_ft
if ! ok $d; then
  mkdir -p $d
  cp $R/build_1of4_195k/build.yaml $d/build.yaml
  echo $B/accuracy/rml/export_ft3/outputs/radioml/streamlined.onnx > $d/model_path.txt
  echo "ft3_1of4_lr5e-4 (export_ft3), target 195k; resumed after the system switch" > $d/note.txt
  echo "195k-ft build start $(date '+%F %T')"
  systemd-run --user --scope --unit=rml-1of4-195k-ft -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-17 nice -n 19 \
    env FINN_WORKERS=1 $B/paper_builds/run_build.sh $d $B/worktrees/paper-rml2
fi
echo "queue done $(date '+%F %T')"
