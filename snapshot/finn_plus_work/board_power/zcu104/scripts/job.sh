#!/bin/bash
# job.sh <unit-suffix> <command...> : run one tool job under the rules of this machine: 16 GB cap (BPWR_MEM overrides), no swap,
# cores 10-19, lowest priority. Tool housekeeping (~/.Xilinx, ~/.Xil, temporary files) is redirected into this folder.
#   - inside a chain service (scripts/start.sh, BPWR_IN_SERVICE=1) the limits are already those of the service:
#     the command just runs;
#   - otherwise the command is started as a detached transient service of its own (it survives the caller) and
#     this script waits for it; output in logs/<unit-suffix>.log, exit status passed on.
# One heavy job at a time.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NAME=$1; shift
export XILINXD_LICENSE_FILE=${XILINXD_LICENSE_FILE:-/home/changhong/.Xilinx}
export HOME="$ROOT/.toolhome"
export TMPDIR="$ROOT/.toolhome/tmp"; mkdir -p "$TMPDIR"
if [ "${BPWR_IN_SERVICE:-0}" = 1 ]; then
	exec taskset -c 10-19 nice -n 19 "$@"
fi
UNIT="bpwr-zcu104-$NAME"
if systemctl --user is-active -q "$UNIT"; then echo "$UNIT is already running"; exit 1; fi
LOG="$ROOT/logs/$NAME.log"; RC="$ROOT/logs/$NAME.rc"; rm -f "$RC"
echo "$UNIT $(date '+%F %T')" >> "$ROOT/logs/units.txt"
printf -v CMD '%q ' "$@"
systemd-run --user --unit="$UNIT" --collect -q -p MemoryMax=${BPWR_MEM:-16G} -p MemorySwapMax=0 --working-directory="$PWD" \
	--setenv=BPWR_IN_SERVICE=1 --setenv=HOME="$HOME" --setenv=TMPDIR="$TMPDIR" --setenv=XILINXD_LICENSE_FILE="$XILINXD_LICENSE_FILE" \
	bash -c "taskset -c 10-19 nice -n 19 $CMD > '$LOG' 2>&1; echo \$? > '$RC'"
while systemctl --user is-active -q "$UNIT"; do sleep 3; done
cat "$LOG"
exit "$(cat "$RC" 2>/dev/null || echo 1)"
