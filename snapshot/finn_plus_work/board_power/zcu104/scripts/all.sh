#!/bin/bash
# all.sh <design> [frequencies] [from-step] : the whole chain for one package. Run it as a detached service with
# scripts/start.sh (the limits of this machine are those of the service); tool jobs go through scripts/job.sh.
#   steps: presim (RTL simulation of the harness with the design: fail before the long build, not after)
#          -> build (Vivado; steps the clock down until timing is met; a null build takes the clock its design reached)
#          -> netlist (post-route funcsim netlist) -> sim (xsim: RTL with the design, negative test, clock gate,
#          post-route) -> sw (the measurement program; built once with xsct and reused while psu_init.tcl is the same)
#          -> hosttest (firmware logic against a model, on the host) -> package (<design>/ with README, SHA256SUMS)
#          -> dryrun (run.tcl against stubs, no hardware)
# Restartable: a finished step leaves build/<design>/stamps/<step>; it is skipped the next time.
#   from-step: forget this step and the later ones first, e.g.  scripts/start.sh jsc_ours "" sim
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"
D=${1:?design}; FREQS=${2:-}; FROM=${3:-}
if [ "$D" = jsc_ours ] && [ "${FORCE_DELIVERED:-0}" != 1 ]; then
	echo "jsc_ours is delivered and has run on the board: it is not rebuilt (FORCE_DELIVERED=1 overrides)"; exit 1
fi
B=$ROOT/build/$D; ST=$B/stamps; mkdir -p "$B" "$ST" "$ROOT/logs" "$ROOT/$D/evidence"
kv() { grep "^$1=" "$2" 2>/dev/null | head -1 | cut -d= -f2-; }
CFG=$ROOT/designs/$D/design.cfg
[ -f "$CFG" ] || { echo "no $CFG"; exit 1; }
NULL_OF=$(kv NULL_OF "$CFG")
if [ -n "$NULL_OF" ] && [ -z "$FREQS" ]; then      # a null build runs at the clock of its design
	K=$(kv fclk_khz "$ROOT/build/$NULL_OF/out/result.txt")
	[ -n "$K" ] && [ "$(kv timing_met "$ROOT/build/$NULL_OF/out/result.txt")" = 1 ] || { echo "##### $D: $NULL_OF is not built yet"; exit 1; }
	FREQS=$(python3 -c "print(f'{$K / 1000:g}')")
fi
steps=(presim build netlist sim sw hosttest package dryrun)
if [ -n "$FROM" ]; then go=0; for s in "${steps[@]}"; do [ "$s" = "$FROM" ] && go=1; [ $go = 1 ] && rm -f "$ST/$s"; done; fi
TCLSH=$(command -v tclsh || echo /home/changhong/anaconda3/bin/tclsh)
echo "##### $D chain started $(date '+%F %T') (frequencies: ${FREQS:-default})"
for s in "${steps[@]}"; do
	if [ -f "$ST/$s" ]; then echo "##### $D $s: done before ($(cat "$ST/$s"))"; continue; fi
	echo "##### $D $s $(date '+%F %T')"
	case $s in
	presim)   # fail fast: the RTL simulation of the harness with the design, before the long build
	          # (PRESIM=0 in design.cfg: skipped, for designs whose simulation takes hours; the sim step runs it anyway)
	          if [ "$(kv PRESIM "$CFG")" = 0 ]; then echo "presim switched off in design.cfg (the sim step runs the same simulation)"; else
	          ONLY=real scripts/job.sh "$D-presim" bash harness/sim/run_sim.sh "$D" "$B/presim" > "$B/presim.out" 2>&1; cat "$B/presim.out"
	          grep -q "scenario=real .*tb_errors=0 PASS" "$B/presim.out"; fi ;;
	build)    scripts/job.sh "$D-build" bash scripts/build.sh "$D" ${FREQS:+"$FREQS"} ;;
	netlist)  if [ "$(kv POSTROUTE "$CFG")" = 0 ]; then echo "post-route netlist simulation switched off in design.cfg"; else
	          ( cd "$B" && source /tools/Xilinx/Vivado/2022.2/settings64.sh && "$ROOT/scripts/job.sh" "$D-netlist" \
	              vivado -mode batch -nojournal -log netlist.log -source "$ROOT/scripts/write_netlists.tcl" -tclargs "$D" > netlist.out 2>&1 \
	              && grep -q "NETLISTS DONE" netlist.out ); fi ;;
	sim)      scripts/job.sh "$D-sim" bash harness/sim/run_sim.sh "$D" "$ROOT/$D/evidence" > "$B/sim.out" 2>&1; cat "$B/sim.out"
	          ! grep -qE "FAIL|tool failure|no RESULT" "$B/sim.out" && grep -q "scenario=real .*PASS" "$B/sim.out" ;;
	sw)       F=$ROOT/build/_fw
	          if [ -f "$F/pwr_app.elf" ] && cmp -s "$F/psu_init.tcl" "$B/out/psu_init.tcl" && [ "$F/pwr_app.elf" -nt "$ROOT/sw/src/main.c" ] \
	             && [ "$F/pwr_app.elf" -nt "$ROOT/sw/src/pwr_sensors.c" ] && [ "$F/pwr_app.elf" -nt "$ROOT/sw/src/pwr_pl.c" ]; then
	              cp -p "$F/pwr_app.elf" "$B/out/pwr_app.elf"; touch "$B/out/pwr_app.elf"
	              echo "program reused from build/_fw (same PS configuration: psu_init.tcl is identical; built from $(cat "$F/built_from"))"
	          else
	              ( cd "$B" && source /tools/Xilinx/Vitis/2022.2/settings64.sh && "$ROOT/scripts/job.sh" "$D-sw" \
	                  xsct "$ROOT/sw/build_sw.tcl" "$D" > sw_build.log 2>&1 && grep -q "SW BUILD DONE" sw_build.log ) \
	              && mkdir -p "$F" && cp -p "$B/out/pwr_app.elf" "$B/out/psu_init.tcl" "$F/" && echo "$D $(date '+%F %T')" > "$F/built_from"
	          fi ;;
	hosttest) scripts/job.sh "$D-hosttest" bash sw/hosttest/run_hosttest.sh "$ROOT/$D/evidence" ;;
	package)  bash scripts/package.sh "$D" ;;
	dryrun)   "$TCLSH" scripts/dryrun_run_tcl.tcl "$ROOT/$D" > "$ROOT/$D/evidence/run_tcl_dryrun.log" 2>&1; tail -n 1 "$ROOT/$D/evidence/run_tcl_dryrun.log"
	          grep -q "DRYRUN PASS" "$ROOT/$D/evidence/run_tcl_dryrun.log" \
	          && ( cd "$ROOT/$D" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS ) ;;
	esac || { echo "##### $D step $s FAILED $(date '+%F %T')"; python3 scripts/status.py > /dev/null 2>&1; exit 1; }
	date '+%F %T' > "$ST/$s"
done
python3 scripts/status.py > /dev/null 2>&1
echo "##### $D all steps done $(date '+%F %T')"
