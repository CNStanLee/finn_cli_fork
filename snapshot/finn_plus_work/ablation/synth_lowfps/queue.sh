#!/bin/bash
# FlowSparse (hybrid: sparse MVU + DA cores) on the pretrained UNSW-NB15 model at the 10k and 100k FPS targets of the
# FINN+ dense builds (HiPEAC Fig. 2, 2026-12-09): same model and accuracy as FINN, so the fronts compare at equal targets
W=/mnt/data6/finn_plus_work/ablation/synth_lowfps
for f in 10000 100000; do
  d=$W/cybsec-mlp-w2a2@$f/hybrid
  systemd-run --user --scope --unit=unswhyb-$f -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 \
    env FINN_WORKERS=1 /mnt/data6/finn_plus_work/paper_builds/run_build.sh $d /mnt/data6/prj/finn_cli_fork >> $W/queue.log 2>&1 &
done
wait
echo "queue done $(date -Is)" >> $W/queue.log
