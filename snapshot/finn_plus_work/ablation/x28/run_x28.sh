#!/bin/bash
# X28 (2026-12-17): estimates of ResNet-18 1:4 on the U55C over the throughput target, execution form chosen per layer (mix) next to N:M units only (nm), tree run/x25-compare.
# Question: where does the mix save most, and how far does each go before the U55C (1,304k LUT, 4,032 RAMB18) is full. 12k FPS is in ablation/x25/est_r18@12000 and paper_builds.
# usage: systemd-run --user --unit=x9-r18est --collect -q -p MemoryMax=16G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work; D=$B/ablation/x28
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
cd $D; echo "start $(date "+%F %T")" >> run.log
for f in 15000 20000 10000 4000 30000 12000; do for m in mix nm; do
  o=$D/$m@$f; [ -f $o/result.txt ] && continue; mkdir -p $o
  sed -e "s/^target_fps: .*/target_fps: $f/" -e "s/^save_intermediate_models: .*/save_intermediate_models: false/" $B/ablation/x25/est_r18@12000/build.yaml > $o/build.yaml
  [ $m = nm ] && sed -i -e '/^enable_da_mvau:/d' -e '/^da_mvau_unroll:/d' -e '/^fuse_unrolled_layers:/d' $o/build.yaml
  cp $B/ablation/x25/est_r18@12000/model_path.txt $o/
  $B/scratch/memgate.sh 14 $B/paper_builds/run_build.sh $o $B/worktrees/x25 >> run.log 2>&1
  python3 - $o >> run.log 2>&1 <<'P'
import json, sys
d = sys.argv[1] + "/output/report/"
e = json.load(open(d + "estimate_layer_resources.json")); t = e["total"]; p = json.load(open(d + "estimate_network_performance.json"))
print(sys.argv[1].split("/")[-1], f"LUT {t['LUT']:.0f} B18 {t['BRAM_18K']:.0f} URAM {t.get('URAM', 0):.0f} DSP {t['DSP']:.0f} fps {p['estimated_throughput_fps']:.0f} fused {[round(e[k]['LUT']) for k in e if 'Fused' in k]}")
P
done; done
echo "done $(date "+%F %T")" >> run.log
