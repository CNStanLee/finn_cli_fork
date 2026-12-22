#!/bin/bash
# Copyright (C) 2026, Changhong Li
# RISC-V soft-core offload with the adder graph as Clava's input (2026-12-10). usage: run_rv_graph.sh TAG NET VN [REF]
#   1. Clava (graph2c_rv.js) reads da4ml's graph file of NET and generates da_fn() in the kernel skeleton, then
#      instruments the benchmark; no Python emitter is involved
#   2. riscv64-unknown-elf-gcc builds it as in run_rv.sh
#   3. if REF is given, the firmware is compared byte by byte with build/REF/fw.bin (the emit_c.py flow)
#   4. Verilator runs PicoRV32 on it (skipped with NOSIM=1)
set -e
TAG=$1; NET=$2; VN=$3; REF=$4
R=/mnt/data6/finn_plus_work/cpu_offload/riscv
K=/mnt/data6/finn_plus_work/cpu_offload/kernels/$NET
IN=$R/clava_in/$TAG; OUT=$R/woven; B=$R/build/$TAG
mkdir -p "$IN" "$OUT" "$B" /mnt/data6/finn_plus_work/cpu_offload/home
cp $R/fw/rv_bench.c $R/fw/rt.h $K/dense.h "$IN/"; cp $R/fw/da_native_skeleton.h "$IN/da_native.h"
python3 $R/make_vectors.py $K/vectors.bin "$IN/vectors.h" "$VN"
cp "$IN/vectors.h" "$B/"
DOCK="docker run --rm -u $(id -u):$(id -g) --cpuset-cpus=6-19 --memory=10g -e JAVA_TOOL_OPTIONS=-Xmx7g -e HOME=/work/home -e npm_config_cache=/work/home/.npm -v /mnt/data6/finn_plus_work/cpu_offload:/work"
$DOCK -e DA_GRAPH=/work/kernels/$NET/da/model/comb.json.gz clava-cpu:3.5.3 bash -c "cd /opt/clava && cp /work/riscv/graph2c_rv.js /work/riscv/da_graph.mjs . && npx clava classic /opt/clava/graph2c_rv.js -p /work/riscv/clava_in/$TAG -std c11 -pi -o /work/riscv/woven -of $TAG" > "$B/clava.log" 2>&1 || { tail -30 "$B/clava.log"; exit 1; }
grep graph2c_rv "$B/clava.log"
cp "$OUT/$TAG/$TAG/rv_bench.c" "$OUT/$TAG/$TAG/dense.h" "$OUT/$TAG/$TAG/da_native.h" "$B/"
grep -c 'v[0-9]* = ' "$B/da_native.h" | sed 's/^/statements in the woven da_native.h: /'
grep -c 'rdcycle()' "$B/rv_bench.c" | sed 's/^/rdcycle calls after weaving: /'
$DOCK -w /work/riscv/build/$TAG riscv-soft:1 bash -c "riscv64-unknown-elf-gcc -march=rv32im_zicsr_zicntr -mabi=ilp32 -O3 -ffreestanding -nostdlib -nostartfiles -msmall-data-limit=0 -T ../../fw/link.ld -I../../fw ../../fw/start.S rv_bench.c ../../fw/rt.c -o fw.elf -lgcc && riscv64-unknown-elf-objcopy -O binary fw.elf fw.bin && riscv64-unknown-elf-size -A fw.elf | grep -E '^\.(text|rodata|data|bss|vectors|vbss) '"
python3 $R/mkhex.py "$B/fw.bin" "$B/fw.hex"
if [ -n "$REF" ]; then
  if cmp -s "$B/fw.bin" "$R/build/$REF/fw.bin"; then echo "firmware identical to build/$REF/fw.bin ($(stat -c %s "$B/fw.bin") bytes, sha256 $(sha256sum "$B/fw.bin" | cut -c1-16))"
  else echo "firmware DIFFERS from build/$REF/fw.bin"; cmp "$B/fw.bin" "$R/build/$REF/fw.bin" | head -2; fi
fi
[ -n "$NOSIM" ] && exit 0
start=$(date +%s)
$DOCK -w /work/riscv/build/$TAG riscv-soft:1 ../obj/Vtb +hex=fw.hex | tee "$B/sim.log"
echo "sim wall: $(( $(date +%s) - start )) s"
