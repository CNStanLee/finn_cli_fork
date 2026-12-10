#!/bin/bash
# start.sh <design> [frequencies] [from-step]   start the whole chain of one package (scripts/all.sh)
# start.sh -q "<design> <design> ..."            several packages one after the other
# The chain runs as ONE detached transient service bpwr-zcu104-<design|queue> (16 GB cap, BPWR_MEM=24G overrides; no swap, cores 10-19,
# nice 19) and survives the caller. Finished steps are remembered in build/<design>/stamps: starting a chain again
# continues where it stopped. Logs: logs/chain_<design>.log. Wait with scripts/wait.sh <design|queue>.
# One heavy job at a time: refuses to start while another bpwr-zcu104 unit is active.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/logs" "$ROOT/.toolhome/tmp"
if [ "$1" = -q ]; then
	NAME=queue; L="$ROOT/logs/launch_queue.sh"
	{ echo "#!/bin/bash"; echo "cd '$ROOT'"
	  for d in $2; do echo "bash scripts/all.sh '$d' >> 'logs/chain_$d.log' 2>&1 || echo \"QUEUE: $d failed\" >> logs/queue.log"; done
	  echo "echo \"QUEUE finished \$(date '+%F %T')\" >> logs/queue.log"; } > "$L"
else
	NAME=$1; L="$ROOT/logs/launch_$NAME.sh"
	{ echo "#!/bin/bash"; echo "cd '$ROOT'"; echo "bash scripts/all.sh '$1' '${2:-}' '${3:-}' >> 'logs/chain_$1.log' 2>&1"; } > "$L"
fi
UNIT="bpwr-zcu104-$NAME"
if systemctl --user list-units 'bpwr-zcu104-*' --state=active --no-legend | grep -q .; then
	echo "a bpwr-zcu104 job is already running:"; systemctl --user list-units 'bpwr-zcu104-*' --state=active --no-legend; exit 1
fi
echo "$UNIT $(date '+%F %T')" >> "$ROOT/logs/units.txt"
systemd-run --user --unit="$UNIT" --collect -q -p MemoryMax=${BPWR_MEM:-16G} -p MemorySwapMax=0 --working-directory="$ROOT" \
	--setenv=BPWR_IN_SERVICE=1 --setenv=HOME="$ROOT/.toolhome" --setenv=TMPDIR="$ROOT/.toolhome/tmp" \
	--setenv=XILINXD_LICENSE_FILE=/home/changhong/.Xilinx \
	taskset -c 10-19 nice -n 19 bash "$L"
echo "started $UNIT"
