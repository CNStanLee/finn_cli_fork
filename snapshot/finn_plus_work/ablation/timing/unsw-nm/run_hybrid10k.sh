#!/bin/bash
# Design time of the Prop. 10k FPS row of Table II, timed alone after the queue of resume_after_switch.sh
# (dense@1000000 last). The JSC place-and-route queue (jsc/queue_c2.sh) waits for this result.
T=/mnt/data6/finn_plus_work/ablation/timing/unsw-nm
until [ -f $T/dense@1000000/result.txt ] && ! systemctl --user is-active --quiet unsw-timing3.scope; do sleep 60; done
cd $T
export FINN_WORKERS=2
/mnt/data6/finn_plus_work/paper_builds/run_build.sh $T/hybrid@10000 /mnt/data6/finn_plus_work/worktrees/paper-rml >> run_hybrid10k.log 2>&1
