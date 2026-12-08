#!/bin/bash
# After the two 1:4 fine-tunes with frozen activation scales (ft3_1of4_lr2e-4, ft3_1of4_lr5e-4):
#  1. pick the one with the higher validation accuracy after the last epoch (selection on the validation split only),
#  2. export + streamline it (export_ft3), compare the streamlined model with PyTorch on 2000 frames, check lane 1:4,
#  3. start the dense control with the same recipe on the GPU (ft3_dense_lr<chosen>),
#  4. once the ResNet-18 OOC rerun (unit r18-ooc3) has finished and freed cores 6-12, build the chosen model as
#     build_1of4 was built (without the node-by-node verification) as unit rml-1of4-ft.
A=/mnt/data6/finn_plus_work/accuracy/rml
R=/mnt/data6/finn_plus_work/pareto/rml
PY=/mnt/data6/finn_plus_work/envs/fxt/bin/python
for r in ft3_1of4_lr2e-4 ft3_1of4_lr5e-4; do until [ -f $A/$r/result.txt ]; do sleep 60; done; done
best=$(python3 - <<PY
import json, os
best = None
for r in ("ft3_1of4_lr2e-4", "ft3_1of4_lr5e-4"):
    if open(f"$A/{r}/result.txt").read().split()[0] != "0":
        continue
    log = json.load(open(f"$A/{r}/log.json"))
    v = log["epochs"][-1]["valid"]
    print(f"{r}: valid {v:.2f}%, eval {log['finetuned_eval']:.2f}%", file=open("$A/post_ft3.choice", "a"))
    if best is None or v > best[1]:
        best = (r, v)
print(best[0] if best else "")
PY
)
cat $A/post_ft3.choice
[ -n "$best" ] || { echo "both fine-tunes failed"; exit 3; }
echo "chosen: $best"
lr=${best##*_lr}
# 3. dense control, same recipe, GPU free now
mkdir -p $A/ft3_dense_lr$lr
systemd-run --user --scope --unit=rml-ft3-dense -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 18-19 nice -n 19 \
    $A/run.sh $A/ft3_dense_lr$lr --prune none --epochs 40 --lr $lr --wd 1e-5 --kd 0.5 --freeze-act-scales &
# 2. export and checks
rm -rf $A/export_ft3; mkdir -p $A/export_ft3; echo $best > $A/export_ft3/source.txt
nice -n 19 taskset -c 17 $PY $A/export_rml.py $A/$best/model.pt $A/export_ft3 > $A/export_ft3.log 2>&1 || { echo "export failed"; tail -5 $A/export_ft3.log; exit 4; }
M=$A/export_ft3/outputs/radioml/streamlined.onnx
nice -n 19 taskset -c 17 $PY $A/stream_vs_torch.py $A/$best/model.pt $M 2000 2>&1 | grep -v Warn | tail -1 | tee $A/export_ft3_vs_torch.txt
(cd /mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff && source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1 && \
 python3 check_onnx.py $M layers_transformer_radioml.json 1:4) > $A/export_ft3_check.log 2>&1 || { echo "not lane 1:4"; cat $A/export_ft3_check.log; exit 5; }
tail -3 $A/export_ft3_check.log
# 4. hardware build
d=$R/build_1of4_ft; mkdir -p $d
python3 -c "
s = open('$R/build_1of4/build.yaml').read()
open('$d/build.yaml', 'w').write(s[:s.index('verify_steps:')])"
echo $M > $d/model_path.txt
echo "$best (export_ft3)" > $d/note.txt
until [ -f /mnt/data6/finn_plus_work/paper_builds/r18_1of4_ft/result.txt ] && ! systemctl --user is-active --quiet r18-ooc3.scope; do sleep 120; done
echo "build start $(date '+%F %T')"
systemd-run --user --scope --unit=rml-1of4-ft -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-12 nice -n 19 \
    env FINN_WORKERS=2 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $d /mnt/data6/finn_plus_work/worktrees/paper-rml2
echo "build end $(date '+%F %T') $(cat $d/result.txt)"
wait
