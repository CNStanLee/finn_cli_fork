#!/bin/bash
# X33, dense (2026-12-17): how far does the dense ResNet-18 (HLS matrix units, as r18_hls_6k) go on the U55C once shallow weight memories are counted as LUTs? The limit of 6.1k FPS (7k: 133 % of the
# block RAM) came from the old estimate. usage: systemd-run --user --unit=x9-dense33 --collect -q -p MemoryMax=16G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
B=/mnt/data6/finn_plus_work; cd $B/ablation/x33; echo "start $(date "+%F %T")" >> dense.log
for f in 7000 8000 12000 6000 10000 16000; do
  d=$PWD/est_dense_r18@$f; mkdir -p $d; cp $B/paper_builds/r18_hls_6k/model_path.txt $d/
  python3 - $B/paper_builds/r18_hls_6k/build.yaml $f > $d/build.yaml <<'Y'
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r"(?m)^target_fps: .*", "target_fps: " + sys.argv[2], s)
s = re.sub(r"(?m)^stop_step: .*", "stop_step: step_generate_estimate_reports", s)
s = re.sub(r"(?m)^save_intermediate_models: .*", "save_intermediate_models: false", s)
print(s.replace("- stitched_ip\n", "").replace("- out_of_context_synth\n", ""), end="")
Y
  . $B/scratch/mymem.sh; while [ "$(avail)" -lt 14 ]; do sleep 20; done
  $B/paper_builds/run_build.sh $d $B/worktrees/x33 >> dense.log 2>&1
  python3 - $d >> dense.log 2>&1 <<'Y'
import json, sys
r = sys.argv[1] + "/output/report/"
t = json.load(open(r + "estimate_layer_resources.json"))["total"]; p = json.load(open(r + "estimate_network_performance.json"))
print(sys.argv[1].split("/")[-1], f"LUT {t['LUT']:.0f} ({t['LUT'] / 13036.8:.0f} %) RAMB18 {t['BRAM_18K']:.0f} ({t['BRAM_18K'] / 40.32:.0f} %) DSP {t['DSP']:.0f} fps {p['estimated_throughput_fps']:.0f}")
Y
done
echo "done $(date "+%F %T")" >> dense.log
