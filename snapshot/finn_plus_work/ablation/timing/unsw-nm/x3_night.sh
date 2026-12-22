#!/bin/bash
# 2026-12-15 night: the timing builds that still lack a result, each alone, then the same-flow FINN rebuild of the unrolled
# UNSW-NB15 MLP alone (jsc_chain/run_unsw_uns.sh, about 10 h). Waits until the operator points (x1c-ops) and any x15-* job
# have finished, so that nothing else runs next to a timed build.
# usage: systemd-run --user --unit=x3-timing --collect -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 6-17 nice -n 19 ./x3_night.sh
B=/mnt/data6/finn_plus_work
T=$B/ablation/timing/unsw-nm
busy() { systemctl --user list-units --no-legend --state=active "x1*" "x15-*" "bpwr-*" 2>/dev/null | grep -q .; }
while busy; do sleep 30; done
cd $T
echo "x3 night start $(date "+%F %T")" >> run_x3_night.log
export FINN_WORKERS=2
for d in hybrid@1000000 dense@1000000 hybrid@10000; do
  $B/paper_builds/run_build.sh $T/$d $B/worktrees/paper-rml >> run_x3_night.log 2>&1
done
echo "unsw uns rebuild start $(date "+%F %T")" >> run_x3_night.log
$B/jsc_chain/run_unsw_uns.sh >> run_x3_night.log 2>&1
echo "x3 night done $(date "+%F %T")" >> run_x3_night.log
