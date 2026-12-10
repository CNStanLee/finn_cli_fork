#!/bin/bash
# wait.sh <design|queue> [max seconds, default 540] : wait until the chain service has finished (or the time is up),
# then show where it is. Exit status 0 = finished, 3 = still running.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UNIT="bpwr-zcu104-$1"; MAX=${2:-540}; t=0
while systemctl --user is-active -q "$UNIT" && [ $t -lt "$MAX" ]; do sleep 5; t=$((t + 5)); done
for f in "$ROOT"/logs/chain_*.log; do
	[ "$1" = queue ] || [ "$f" = "$ROOT/logs/chain_$1.log" ] || continue
	echo "== $(basename "$f"): $(grep -E '^#####' "$f" | tail -n 3 | tr '\n' ' ')"
done
if systemctl --user is-active -q "$UNIT"; then echo "STILL RUNNING after ${t}s"; exit 3; fi
echo "FINISHED"
