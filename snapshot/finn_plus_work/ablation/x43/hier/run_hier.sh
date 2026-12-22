#!/bin/bash
# 2026-12-18: per-module utilisation of placed designs with and without input reordering (X43 against X34/X35), routed checkpoints
# copied or taken from the packed FINN_TMP.tar.zst (the archives stay as they are)
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
A=/mnt/data6/finn_plus_work/ablation; H=$A/x43/hier; U=/mnt/data6/finn_plus_work/paper_builds/util_hier; cd $H
for d in x34/real_nm_UNSW_1of4@2000000 x43/real_nm_UNSW_1of4@2000000 x35/real_nm_lane0@2000000 x43/real_nm_lane0@2000000; do
  n=$(echo $d | tr '/@' '__'); mkdir -p $H/$n
  dcp=$(python3 -c "import json; print(json.load(open('$A/$d/output/report/ooc_synth_and_timing.json'))['routed_dcp'])")
  rel=${dcp#$A/$d/}
  if [ -f "$dcp" ]; then cp "$dcp" $H/$n/; else tar -I zstd -xf $A/$d/FINN_TMP.tar.zst -C $H/$n "$rel" && mv $H/$n/$rel $H/$n/; fi
  echo "$n $(date +%T) $(ls -la $H/$n/finn_design_routed.dcp | awk '{print $5}')"
  vivado -mode batch -nojournal -nolog -source $U/hier.tcl -tclargs $H/$n/finn_design_routed.dcp $H/$n.rpt > $H/$n.log 2>&1
  echo "$n report exit $? $(date +%T)"
done
echo "done $(date "+%F %T")"
