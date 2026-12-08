#!/bin/bash
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/latency/partcheck
vivado -mode batch -nojournal -log vivado.log -source part.tcl > out.txt 2>&1
grep -E "^PART|U55C_|ERROR" out.txt > result.txt
