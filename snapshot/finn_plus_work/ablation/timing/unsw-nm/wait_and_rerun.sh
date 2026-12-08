#!/bin/bash
# Rerun the Table II timing builds once the large builds are done, so that they run as the 5M rows did
# (the small builds together, nothing else on the machine). The runs of 12-07, slowed by the large builds,
# are kept in void_1207/.
B=/mnt/data6/finn_plus_work
T=$B/ablation/timing/unsw-nm
until [ -f $B/paper_builds/r18_1of4_ft/result.txt ] && [ -f $B/pareto/rml/build_dense/result.txt ] \
      && [ -f $B/pareto/rml/build_1of4/result.txt ]; do sleep 120; done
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
