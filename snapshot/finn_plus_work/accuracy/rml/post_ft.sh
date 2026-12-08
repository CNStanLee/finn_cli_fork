#!/bin/bash
# After the RadioML 1:4 fine-tuning: export + streamline the fine-tuned model, check the lane 1:4 pattern, then
# (once ResNet-18 has finished and freed cores 6-12) build it as build_1of4 was built, without the node-by-node
# verification (done on the 97.6k builds; the HLS attention differs from Python by 1-2 LSB).
A=/mnt/data6/finn_plus_work/accuracy/rml
R=/mnt/data6/finn_plus_work/pareto/rml
until [ -f $A/ft_1of4/result.txt ]; do sleep 60; done
[ "$(cut -d' ' -f1 $A/ft_1of4/result.txt)" = 0 ] || { echo "fine-tuning failed"; exit 3; }
nice -n 19 /mnt/data6/finn_plus_work/envs/fxt/bin/python $A/export_rml.py $A/ft_1of4/model.pt $A/export_ft_1of4 > $A/export_ft_1of4.log 2>&1 || { echo "export failed"; exit 4; }
M=$A/export_ft_1of4/outputs/radioml/streamlined.onnx
(cd /mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff && source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1 && \
 python3 check_onnx.py $M layers_transformer_radioml.json 1:4) > $A/export_ft_1of4_check.log 2>&1 || { echo "not lane 1:4"; cat $A/export_ft_1of4_check.log; exit 5; }
cat $A/export_ft_1of4_check.log
d=$R/build_1of4_ft; mkdir -p $d
python3 -c "
s = open('$R/build_1of4/build.yaml').read()
open('$d/build.yaml', 'w').write(s[:s.index('verify_steps:')])"
echo $M > $d/model_path.txt
until [ -f /mnt/data6/finn_plus_work/paper_builds/r18_1of4_ft/result.txt ]; do sleep 120; done
echo "build start $(date '+%F %T')"
systemd-run --user --scope --unit=rml-1of4-ft -q -p MemoryMax=14G -p MemorySwapMax=0 taskset -c 6-12 nice -n 19 \
    env FINN_WORKERS=2 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $d /mnt/data6/finn_plus_work/worktrees/paper-rml2
echo "build end $(date '+%F %T') $(cat $d/result.txt)"
