#!/bin/bash
# After the two 1:4 fine-tunes of 2026-12-08 evening (rml_nm2.py, dropout 0.1; fixed masks or SR-STE):
#  1. pick the one with the higher validation accuracy after the last epoch (validation split only),
#  2. start the dense control with the same recipe (dropout 0.1) on the GPU,
#  3. export + streamline (export_ft4), compare with PyTorch on 2000 frames, check lane 1:4,
#  4. build the chosen model at 97.6k (build_1of4_ft4, cores 6-11, 14G)
#     and 195k FPS (build_1of4_195k_ft4, cores 12-17, 24G, one simulation worker), as build_1of4_ft / build_1of4_195k.
A=/mnt/data6/finn_plus_work/accuracy/rml
R=/mnt/data6/finn_plus_work/pareto/rml
T=/mnt/data6/finn_plus_work/ablation/timing/unsw-nm
PY=/mnt/data6/finn_plus_work/envs/fxt/bin/python
RUNS="ft4_1of4_do0.1 ft4_1of4_srste_do0.1"
for r in $RUNS; do until [ -f $A/$r/result.txt ]; do sleep 60; done; done
best=$(python3 - <<PY
import json
best = None
for r in "$RUNS".split():
    if open(f"$A/{r}/result.txt").read().split()[0] != "0":
        continue
    log = json.load(open(f"$A/{r}/log.json"))
    v = log["epochs"][-1]["valid"]
    print(f"{r}: valid {v:.2f}%, eval {log['finetuned_eval']:.2f}%", file=open("$A/post_ft4.choice", "a"))
    if best is None or v > best[1]:
        best = (r, v)
print(best[0] if best else "")
PY
)
cat $A/post_ft4.choice
[ -n "$best" ] || { echo "both fine-tunes failed"; exit 3; }
echo "chosen: $best"
# 2. dense control, same recipe
mkdir -p $A/ft4_dense_do0.1
systemd-run --user --scope --unit=rml-ft4-dense -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 18-19 nice -n 19 \
    $A/run2.sh $A/ft4_dense_do0.1 --prune none --epochs 40 --lr 5e-4 --wd 1e-5 --kd 0.5 --freeze-act-scales --dropout 0.1 &
# 3. export and checks
rm -rf $A/export_ft4; mkdir -p $A/export_ft4; echo $best > $A/export_ft4/source.txt
nice -n 19 taskset -c 18-19 $PY $A/export_rml.py $A/$best/model.pt $A/export_ft4 > $A/export_ft4.log 2>&1 || { echo "export failed"; tail -5 $A/export_ft4.log; exit 4; }
M=$A/export_ft4/outputs/radioml/streamlined.onnx
nice -n 19 taskset -c 18-19 $PY $A/stream_vs_torch.py $A/$best/model.pt $M 2000 2>&1 | grep -v Warn | tail -1 | tee $A/export_ft4_vs_torch.txt
(cd /mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff && source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1 && \
 python3 check_onnx.py $M layers_transformer_radioml.json 1:4) > $A/export_ft4_check.log 2>&1 || { echo "not lane 1:4"; cat $A/export_ft4_check.log; exit 5; }
tail -3 $A/export_ft4_check.log
# 4. hardware builds, after the timing builds
for spec in "build_1of4_ft4|build_1of4_ft|6-11|14G|2|rml-1of4-ft4" "build_1of4_195k_ft4|build_1of4_195k|12-17|24G|1|rml-1of4-195k-ft4"; do
  IFS='|' read -r name from cores mem workers unit <<< "$spec"
  d=$R/$name; mkdir -p $d
  python3 -c "
s = open('$R/$from/build.yaml').read()
open('$d/build.yaml', 'w').write(s[:s.index('verify_steps:')] if 'verify_steps:' in s else s)"
  echo $M > $d/model_path.txt
  echo "$best (export_ft4), build.yaml of $from; started by post_ft4.sh" > $d/note.txt
  echo "$name start $(date '+%F %T')"
  systemd-run --user --scope --unit=$unit -q -p MemoryMax=$mem -p MemorySwapMax=0 taskset -c $cores nice -n 19 \
      env FINN_WORKERS=$workers /mnt/data6/finn_plus_work/paper_builds/run_build.sh $d /mnt/data6/finn_plus_work/worktrees/paper-rml2 &
done
wait
echo "all done $(date '+%F %T')"
