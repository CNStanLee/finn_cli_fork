#!/bin/bash
# Copyright (C) 2026, Changhong Li
# run_wordtimes.sh <design> <rv_soc source> <include dir> [words] : cycle of every word of designs/<design>/fw/kernel.hex
# (tb_wordtimes.v, Verilator in the docker image riscv-soft:1) -> designs/rv_common/wordtimes/<design>.txt
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
D=$1; SOC=$2; INC=$3; W=${4:-120}
PV=/mnt/data6/finn_plus_work/cpu_offload/riscv/picorv32/picorv32.v
HEX=$ROOT/designs/$D/fw/kernel.hex
MW=$(grep -o 'MEM_WORDS([0-9]*)' "$ROOT/designs/$D/dut_wrap.sv" | grep -o '[0-9]*')
OBJ=$ROOT/build/_wordtimes/$D; rm -rf "$OBJ"; mkdir -p "$OBJ"
docker run --rm --network none -u "$(id -u):$(id -g)" --cpuset-cpus=10-19 --memory=4g -v /mnt/data6/finn_plus_work:/mnt/data6/finn_plus_work riscv-soft:1 bash -c "
  set -e
  verilator --binary -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN --top-module tb_wordtimes -I$INC -GMEM_WORDS=$MW -GINIT='\"$HEX\"' \
    $HERE/tb_wordtimes.v $SOC $PV -Mdir $OBJ -j 4 > $OBJ/verilator.log 2>&1
  $OBJ/Vtb_wordtimes +words=$W" | grep -E "^(WORD|TRAP)" > "$HERE/$D.txt"
echo "$D: MEM_WORDS=$MW, $(grep -c ^WORD "$HERE/$D.txt") words -> $HERE/$D.txt"
