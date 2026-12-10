#!/bin/bash
# build.sh <design> [frequencies in MHz; default: FREQS of design.cfg, else "500 450 400 350 300"] [impl: default|explore]
# Generates the configuration and runs build.tcl; steps the DUT clock down until timing is met (a near miss is
# first retried at the same clock with the explore strategy).
# Run it through scripts/job.sh:   scripts/job.sh build bash scripts/build.sh jsc_ours
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DESIGN=${1:?design}; IMPL=${3:-default}
# frequencies to try, highest first: argument, else FREQS of design.cfg, else the default list
FREQS=${2:-$(grep '^FREQS=' "$ROOT/designs/$DESIGN/design.cfg" | head -1 | cut -d= -f2-)}
FREQS=${FREQS:-"500 450 400 350 300"}
source /tools/Xilinx/Vivado/2022.2/settings64.sh
B=$ROOT/build/$DESIGN; mkdir -p "$B"
try() {  # <MHz> <default|explore> : one Vivado run; status 0 = timing met, 2 = built but timing not met, 1 = failed
	local f=$1 impl=$2
	echo "=== $DESIGN at $f MHz ($impl) $(date '+%F %T')"
	python3 "$ROOT/scripts/gen_cfg.py" "$DESIGN" "$B" "$f" || return 1
	rm -f "$B/out/result.txt"
	( cd "$B" && vivado -mode batch -nojournal -log "$B/vivado_${f}_$impl.log" -source "$ROOT/build.tcl" -tclargs "$DESIGN" "$impl" > "$B/vivado_${f}_$impl.out" 2>&1 )
	local rc=$?
	grep -E "^(BUILD_RESULT|BUILD DONE|ERROR)" "$B/vivado_${f}_$impl.out"
	[ $rc -eq 0 ] && [ -f "$B/out/result.txt" ] || { echo "BUILD FAILED at $f MHz (exit $rc), see $B/vivado_${f}_$impl.log"; return 1; }
	if grep -q "^timing_met=1" "$B/out/result.txt"; then
		( cd "$B/out" && unzip -o -q "pwr_$DESIGN.xsa" psu_init.tcl )
		echo "=== timing met at $f MHz ($impl) $(date '+%F %T')"; cat "$B/out/result.txt"; return 0
	fi
	echo "=== timing NOT met at $f MHz ($impl):"; cat "$B/out/result.txt"; return 2
}
for f in $FREQS; do
	try "$f" "$IMPL"; rc=$?
	[ $rc -eq 0 ] && exit 0
	[ $rc -eq 1 ] && exit 1
	# a near miss (worst slack better than -0.15 ns, hold and pulse width met) gets one more run with the
	# Performance_ExplorePostRoutePhysOpt strategy before the clock is stepped down
	if [ "$IMPL" = default ] && python3 - "$B/out/result.txt" <<'PY'
import sys
r = dict(l.strip().split("=", 1) for l in open(sys.argv[1]) if "=" in l)
sys.exit(0 if float(r["wns_ns"]) > -0.15 and float(r["whs_ns"]) >= 0 and float(r["wpws_ns"]) >= 0 else 1)
PY
	then
		try "$f" explore; rc=$?
		[ $rc -eq 0 ] && exit 0
		[ $rc -eq 1 ] && exit 1
	fi
done
echo "no frequency of '$FREQS' met timing"; exit 2
