#!/bin/bash
# 2026-12-18: per-layer placed resources (matrix core and weight stream apart) of every placed small design, to calibrate the estimates by
# execution form (lane N:M, SF-CSR without pattern, reordered, fused adder graph, HLS). One Vivado at a time, about 30 s and 3.3 GB each.
# Routed checkpoints are copied, or taken out of the packed FINN_TMP.tar.zst (archives untouched); the copy is removed after the report.
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
A=/mnt/data6/finn_plus_work/ablation; C=$A/calib; cd $C
while true; do
  n_done=0
  for j in $A/x*/real_*/output/report/ooc_synth_and_timing.json; do
    d=${j%/output/report/ooc_synth_and_timing.json}; rel=${d#$A/}; n=$(echo $rel | tr '/@' '__')
    [ -f $C/$n.rpt ] && continue
    dcp=$(python3 -c "import json; print(json.load(open('$j'))['routed_dcp'])")
    mkdir -p $C/tmp_$n
    if [ -f "$dcp" ]; then cp "$dcp" $C/tmp_$n/finn_design_routed.dcp
    elif [ -f $d/FINN_TMP.tar.zst ]; then tar -I zstd -xf $d/FINN_TMP.tar.zst -C $C/tmp_$n "${dcp#$d/}" && mv "$C/tmp_$n/${dcp#$d/}" $C/tmp_$n/finn_design_routed.dcp
    fi
    if [ -f $C/tmp_$n/finn_design_routed.dcp ]; then
      vivado -mode batch -nojournal -nolog -source $C/depth3.tcl -tclargs $C/tmp_$n/finn_design_routed.dcp $C/$n.rpt > $C/$n.log 2>&1
      echo "$n exit $? $(date +%T)"
      rm -f $C/tmp_$n/finn_design_routed.dcp
    else echo "$n no checkpoint"; touch $C/$n.rpt; fi
    find $C/tmp_$n -depth -type d -empty -delete
    n_done=$((n_done + 1))
  done
  [ $n_done -eq 0 ] && break
done
echo "done $(date "+%F %T")"
