#!/bin/bash
# 2026-12-18: estimate of r18 1:4 at 12k with tree x41 (= the folding of r18_reorder_12k), every folding SpecializeSparseMVAU judged written to probe.jsonl
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
root=/mnt/data6/finn_plus_work/worktrees/x41
export PYTHONPATH="$root/src:$root:$root/finn_xsi" FOLD_PROBE_OUT=/mnt/data6/finn_plus_work/ablation/fold128/probe.jsonl
d=/mnt/data6/finn_plus_work/ablation/fold128/est_r18@12000; cd $d
start=$(date +%s)
python3 /mnt/data6/finn_plus_work/ablation/fold128/fold_probe.py build build.yaml "$(cat model_path.txt)" --build-path "$d/FINN_TMP" -n 2 --batch > console.log 2>&1
echo "$? $(( $(date +%s) - start ))" > result.txt
