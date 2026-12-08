#!/bin/bash
# Rerun the Table II timing builds once no build listed in blockers.txt (systemd scope names, re-read every check)
# is running and ResNet-18 has its result, so that they run alone. The 12-07 runs are kept in void_1207/.
B=/mnt/data6/finn_plus_work
T=$B/ablation/timing/unsw-nm
busy() { while read u; do [ -n "$u" ] && systemctl --user is-active --quiet "$u.scope" && return 0; done < $T/blockers.txt; return 1; }
until [ -f $B/paper_builds/r18_1of4_ft/result.txt ] && ! busy; do sleep 120; done
mkdir -p $T/void_1207
mv $T/run.log $T/STOPPED.txt $T/void_1207/ 2>/dev/null
for d in dense@10000 dense@100000 hybrid@100000 hybrid@1000000; do
    mkdir -p $T/void_1207/$d
    for f in FINN_TMP output console.log result.txt void.txt; do
        [ -e $T/$d/$f ] && mv $T/$d/$f $T/void_1207/$d/
    done
done
echo "start $(date '+%F %T')"
systemd-run --user --scope --unit=unsw-timing2 -q -p MemoryMax=24G -p MemorySwapMax=0 \
    taskset -c 6-19 nice -n 19 $T/run.sh
echo "end $(date '+%F %T')"
cat $T/run.log
for d in dense@10000 dense@100000 hybrid@100000 hybrid@1000000; do echo "$d $(cat $T/$d/result.txt)"; done
