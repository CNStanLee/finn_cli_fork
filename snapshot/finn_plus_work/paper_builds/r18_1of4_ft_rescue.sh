#!/bin/bash
# The OOC synthesis of r18_1of4_ft lost 4 IP runs when /mnt/data6 filled up (12-08 04:3x, my debug dump), so synth_1
# cannot start and the FINN step fails. Once the build has exited: keep its log and result, reset every IP run of the
# stitched project that is not complete (finished runs stay), and rerun only step_out_of_context_synthesis from the
# stitched IP (resume_ooc.sh) with the same source tree, as unit r18-ooc3 on cores 6-12.
P=/mnt/data6/finn_plus_work/paper_builds
B=$P/r18_1of4_ft
until [ -f $B/result.txt ]; do sleep 60; done
echo "first attempt: $(cat $B/result.txt) at $(date '+%F %T')"
if [ "$(cut -d' ' -f1 $B/result.txt)" = 0 ]; then echo "build succeeded, no rescue needed"; exit 0; fi
# IP runs launched by the failed Vivado keep running as their own processes: wait until none has its cwd in the project
busy() { for c in /proc/[0-9]*/cwd; do case "$(readlink $c 2>/dev/null)" in $B/FINN_TMP/vivado_stitch_proj_*) return 0;; esac; done; return 1; }
while busy; do sleep 60; done
mkdir -p $B/attempt1
cp $B/result.txt $B/console.log $B/attempt1/
cp $B/output/build_dataflow.log $B/attempt1/ 2>/dev/null
proj=$(ls -d $B/FINN_TMP/vivado_stitch_proj_*/finn_vivado_stitch_proj.xpr | head -1)
cat > $B/attempt1/reset_failed_runs.tcl <<TCL
open_project $proj
foreach r [get_runs -filter {IS_SYNTHESIS}] {
    if {[get_property NAME \$r] ne "synth_1" && [get_property PROGRESS \$r] ne "100%"} {
        puts "reset [get_property NAME \$r] ([get_property STATUS \$r])"
        reset_run \$r
    }
}
close_project
TCL
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
(cd $B/attempt1 && vivado -mode batch -nojournal -nolog -source reset_failed_runs.tcl > reset_failed_runs.log 2>&1)
grep "^reset" $B/attempt1/reset_failed_runs.log
echo "resume start $(date '+%F %T')"
systemd-run --user --scope --unit=r18-ooc3 -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-12 nice -n 19 \
    env FINN_WORKERS=2 $P/resume_ooc.sh $B /mnt/data6/finn_plus_work/worktrees/paper-run2
echo "resume end $(date '+%F %T') $(cat $B/result.txt)"
