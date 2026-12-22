#!/bin/bash
# RTL check of the transformer at twice the target (build_1of4_195k_ft4) with the four frames of the board package, input paced at its own frame interval (2026-12-22)
B=/mnt/data6/finn_plus_work; D=$B/pareto/rml/build_1of4_195k_ft4; W=$B/pareto/rml/check_195k; mkdir -p $W; cd $D
date "+%F %T extract"
tar -I zstd -xf FINN_TMP.tar.zst --wildcards --no-anchored '*.v' '*.sv' '*.vh' '*.svh' '*.dat' '*.mem' || echo "tar rc $?"
du -sh $D/FINN_TMP
L=$W/srcs.txt; cp output/stitched_ip/all_verilog_srcs.txt $L; miss=0; for f in $(cat $L); do [ -f "$f" ] || { echo "missing $f"; miss=$((miss+1)); }; done; echo "missing files $miss of $(wc -l < $L)"
[ $miss -eq 0 ] || exit 1
PERIOD=1280 MAXCYC=60000 KEEP_SIM=0 bash $B/board_power/zcu104/designs/rml_common/run_stitched_sim.sh $L $B/board_power/zcu104/designs/rml_ours/in.mem $B/pareto/rml/check_195k/sim $W/rtl_paced1280.txt 2
date "+%F %T done"
