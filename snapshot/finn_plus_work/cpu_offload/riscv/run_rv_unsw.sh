#!/bin/bash
# Copyright (C) 2026, Changhong Li
# RISC-V soft-core offload experiment (HiPEAC, 2026-12-09). usage: run_rv.sh TAG NET VN
#   1. Clava (offload_rv.js) weaves the bare-metal benchmark (fw/rv_bench.c + dense.h + da_native.h = emit_c.py --int32)
#   2. riscv64-unknown-elf-gcc -march=rv32im -O3 builds it; the kernel image (code, data, stack) is cut out for rv_soc.v
#   3. Verilator runs PicoRV32 (hw/rv_core.vh) on it: cycles and retired instructions of each kernel, errors
set -e
TAG=$1; NET=$2; VN=$3
R=/mnt/data6/finn_plus_work/cpu_offload/riscv
K=/mnt/data6/finn_plus_work/cpu_offload/kernels/$NET
IN=$R/clava_in/$TAG; OUT=$R/woven; B=$R/build/$TAG
mkdir -p "$IN" "$OUT" "$B" /mnt/data6/finn_plus_work/cpu_offload/home
cp $R/fw/rv_bench.c $R/fw/rt.h $K/dense.h "$IN/"; cp $K/da_native32.h "$IN/da_native.h"
python3 $R/make_vectors.py $K/vectors.bin "$IN/vectors.h" "$VN"
cp "$IN/vectors.h" "$B/"
DOCK="docker run --rm -u $(id -u):$(id -g) --cpuset-cpus=6-19 --memory=10g -e JAVA_TOOL_OPTIONS=-Xmx7g -e HOME=/work/home -e npm_config_cache=/work/home/.npm -v /mnt/data6/finn_plus_work/cpu_offload:/work"
# one Clava at a time: two at once share HOME and one of them failed (2026-12-16); its output is kept in clava.log
flock $R/clava.lock $DOCK clava-cpu:3.5.3 bash -c "cd /opt/clava && cp /work/riscv/offload_rv.js . && npx clava classic /opt/clava/offload_rv.js -p /work/riscv/clava_in/$TAG -std c11 -pi -o /work/riscv/woven -of $TAG" > $B/clava.log 2>&1 || { tail -20 $B/clava.log; exit 1; }
grep offload_rv $B/clava.log
cp "$OUT/$TAG/$TAG/rv_bench.c" "$OUT/$TAG/$TAG/dense.h" "$OUT/$TAG/$TAG/da_native.h" "$B/"
grep -n "s < " "$B/rv_bench.c" | head -3
grep -c 'rdcycle()' "$B/rv_bench.c" | sed 's/^/rdcycle calls after weaving: /'
$DOCK -w /work/riscv/build/$TAG riscv-soft:1 bash -c "riscv64-unknown-elf-gcc -march=rv32im_zicsr_zicntr -mabi=ilp32 -O3 -ffreestanding -nostdlib -nostartfiles -msmall-data-limit=0 -Wl,--defsym=__stack_size=8192 -T ../../fw/link.ld -I../../fw ../../fw/start.S rv_bench.c ../../fw/rt.c -o fw.elf -lgcc && riscv64-unknown-elf-objcopy -O binary fw.elf fw.bin && riscv64-unknown-elf-size -A fw.elf | grep -E '^\.(text|rodata|data|bss|vectors|vbss) ' && riscv64-unknown-elf-nm fw.elf | grep -E ' _kernel_end| _stack_top' "
KEND=0x$(docker run --rm -v /mnt/data6/finn_plus_work/cpu_offload:/work riscv-soft:1 riscv64-unknown-elf-nm /work/riscv/build/$TAG/fw.elf | awk '/ _kernel_end/{print $1}')
python3 $R/mkhex.py "$B/fw.bin" "$B/fw.hex"
python3 $R/mkhex.py "$B/fw.bin" "$B/kernel.hex" "$KEND"
echo "kernel image: $((KEND)) bytes"
if [ ! -x $R/build/obj/Vtb ]; then
  $DOCK -w /work/riscv riscv-soft:1 bash -c "verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN --top-module tb -Ihw hw/tb.v picorv32/picorv32.v -Mdir build/obj -j 8 > build/verilator.log 2>&1"
fi
start=$(date +%s)
$DOCK -w /work/riscv/build/$TAG riscv-soft:1 ../obj/Vtb +hex=fw.hex | tee "$B/sim.log"
echo "sim wall: $(( $(date +%s) - start )) s"
