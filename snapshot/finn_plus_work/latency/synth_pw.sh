#!/bin/bash
# usage: synth.sh <out dir> <top> <clock port> <file list> [clock period in ns, default 5]
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
flist=$(readlink -f "$4")
mkdir -p "$1/viv"; dir=$(readlink -f "$1"); cd "$dir/viv" || exit 2
start=$(date +%s)
vivado -mode batch -nojournal -log vivado.log -source /mnt/data6/finn_plus_work/latency/synth_pw.tcl -tclargs "$dir" "$2" "$3" "$flist" "${5:-5.0}" > /dev/null 2>&1
echo "$(basename "$dir"): exit $? after $(( $(date +%s) - start ))s"
