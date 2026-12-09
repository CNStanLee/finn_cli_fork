#!/bin/bash
# Wait until both RadioML FINN+ builds have written result.txt (and their scopes are gone), then
# launch the full original-FINN ResNet-18 build (all steps through OOC synthesis + rtlsim perf).
W=/mnt/data6/finn_plus_work/orig_finn_r18
A=/mnt/data6/finn_plus_work/pareto/rml/build_1of4_ft4/result.txt
B=/mnt/data6/finn_plus_work/pareto/rml/build_1of4_195k_ft4/result.txt
mkdir -p $W/runs/full
until [ -f "$A" ] && [ -f "$B" ]; do sleep 60; done
for i in $(seq 1 30); do
  systemctl --user is-active -q rml-1of4-ft4.scope || systemctl --user is-active -q rml-1of4-195k-ft4.scope || break
  sleep 10
done
echo "RML result.txt present: $(cat $A) / $(cat $B) at $(date -Is)" >> $W/runs/full/launch.txt
cd $W
systemd-run --user --scope --unit=origfinn-full -q -p MemoryMax=32G -p MemorySwapMax=0 \
  taskset -c 6-17 nice -n 19 ./launch.sh full 32 1 none
