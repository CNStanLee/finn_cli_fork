#!/bin/bash
# run_hosttest.sh [evidence_dir] : compile sw/src for the host against a behavioural model of the board (model.c,
# virtual time) and run the measurement sequence. Tests the firmware's logic and output format and the log checker,
# NOT the real hardware. Variants: PMICs without repeated start, a checker that reports mismatches, no PL image,
# a second run requested with 'r'.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
EVID=${1:-}
W=$(mktemp -d "${TMPDIR:-/tmp}/pwr_hosttest.XXXXXX"); trap 'rm -rf "$W"' EXIT
gcc -std=gnu11 -O1 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -I"$HERE/fake" -I"$ROOT/sw/src" \
	"$ROOT/sw/src/main.c" "$ROOT/sw/src/pwr_pl.c" "$ROOT/sw/src/pwr_sensors.c" "$HERE/model.c" -o "$W/fw" || exit 1
CHK=$ROOT/pkg_template/check_log.py
rc=0
t() {  # name, expected check_log status, grep pattern that must be in the output, env...
	local name=$1 want=$2 pat=$3; shift 3
	env "$@" "$W/fw" > "$W/$name.log" 2> "$W/$name.err"; local frc=$?
	python3 "$CHK" "$W/$name.log" --frames-per-mcycle=1000000 > "$W/$name.chk" 2>&1; local crc=$?
	local vt; vt=$(grep -o "virtual run time [0-9.]* s" "$W/$name.err")
	if [ $frc -eq 0 ] && [ $crc -eq "$want" ] && grep -qE "$pat" "$W/$name.log"; then
		echo "HOSTTEST $name: ok ($vt; checker status $crc as expected; found /$pat/)"
	else
		echo "HOSTTEST $name: FAILED (firmware exit $frc, checker $crc want $want, pattern /$pat/)"; rc=1
		tail -5 "$W/$name.chk"
	fi
}
t default 0 '^RESULT=PASS'
grep -q '^I2C_ERRORS=0' "$W/default.log" || { echo "HOSTTEST default: the absent PMIC page must not count as an I2C error"; rc=1; }
grep -q '^PMIC,U175p3,0x43,3,0xff,0xffff,0xffff,0xffff,NA,NA,NA,0,transfer_error_mask=0x01' "$W/default.log" || { echo "HOSTTEST default: line of the absent PMIC page"; rc=1; }
t no_rs   0 '^PMBUS_READ_MODE=stop-start' MODEL_NO_RS=1
t bad     1 '^RESULT=FAIL,CHECKER' MODEL_BAD=1
t no_pl   1 '^RESULT=FAIL,PL_IMAGE' MODEL_NO_PL=1
t rerun   0 '^RESULT=PASS' MODEL_RERUN=1
[ "$(grep -c '^DONE' "$W/rerun.log")" = 2 ] || { echo "HOSTTEST rerun: expected two runs"; rc=1; }
# ground truth of the model: clock 61 mW, activity 143 mW (plus 0.3 mW/s drift)
python3 - "$W/default.log" <<'PY' || rc=1
import sys
kv = dict(l.strip().split("=", 1) for l in open(sys.argv[1]) if "=" in l and "," not in l.split("=")[0])
ai, ac = float(kv["DELTA_ACTIVE_MINUS_IDLE_mW"]), float(kv["DELTA_ACTIVE_MINUS_CLOCKONLY_mW"])
ok = abs(ai - 204) < 8 and abs(ac - 143) < 6 and abs(int(kv["FCLK_MEASURED_kHz"]) - 500000) < 500
print(f"HOSTTEST model truth: active-idle {ai} (model 204 + drift), active-clock {ac} (model 143 + drift), "
      f"clock {kv['FCLK_MEASURED_kHz']} kHz: {'ok' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
PY
if [ -n "$EVID" ]; then
	mkdir -p "$EVID"
	{ echo "# Output of the firmware on the HOST against sw/hosttest/model.c (a behavioural model in virtual time)."
	  echo "# Every number below comes from that model, NOT from a board. It shows the output format only."
	  cat "$W/default.log"; } | tr -d '\r' > "$EVID/hosttest_example_output_MODEL_NOT_A_MEASUREMENT.log"
	cp "$W/default.chk" "$EVID/hosttest_check_log_output.txt"
fi
[ $rc -eq 0 ] && echo "HOSTTEST: all passed" || echo "HOSTTEST: FAILURES"
[ "${KEEP_HOSTTEST:-0}" = 1 ] && { trap - EXIT; echo "kept $W"; }
exit $rc
