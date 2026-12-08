#!/bin/bash
# usage: synth.sh <config dir>   -- out-of-context synthesis, place and route of one configuration
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
dir=$(readlink -f "$1")
mkdir -p "$dir/viv" && cd "$dir/viv" || exit 2
start=$(date +%s)
vivado -mode batch -nojournal -log vivado.log -source /mnt/data6/finn_plus_work/nm/synth.tcl -tclargs "$dir" > /dev/null 2>&1
echo "$(basename "$dir"): exit $? after $(( $(date +%s) - start ))s"
