#!/bin/bash
# The functional-check simulations of the stitched IPs (run through scripts/job.sh, one after the other):
#   rml_ours: RTL of the stitched IP (build/rml_ours/rtl/srcs.txt) and the OOC netlist
#   rml_finn: RTL reassembled by prep_rtl.py (memory files regenerated) and the OOC netlist
# Results: build/<design>/funcheck/<kind>.txt
Z=/mnt/data6/finn_plus_work/board_power/zcu104
S=$Z/designs/rml_common/run_stitched_sim.sh
for job in ${@:-rml_ours:rtl rml_ours:netlist rml_finn:netlist}; do
	d=${job%%:*}; k=${job##*:}
	mkdir -p $Z/build/$d/funcheck
	if [ $k = rtl ]; then L=$Z/designs/$d/rtl_srcs.txt; else L=$Z/build/$d/netlist_srcs.txt; fi
	echo "=== $d $k $(date '+%F %T')"
	bash $S $L $Z/designs/$d/in.mem $Z/build/$d/sim_$k $Z/build/$d/funcheck/$k.txt ${PASSES:-2} || echo "=== $d $k FAILED"
done
echo "=== all done $(date '+%F %T')"
