#!/bin/bash
# X12 (2026-12-16): the woven benchmarks of earlier runs (build/TAG/rv_bench.c) compiled for RV32I and run on a PicoRV32 without
# multiplier: tuned CSR, straight-line MAC and adder graph. No Clava needed. usage: run_rv32i.sh TAG...
R=/mnt/data6/finn_plus_work/cpu_offload/riscv; cd $R
D="docker run --rm -u $(id -u):$(id -g) --cpuset-cpus=6-19 --memory=6g -v /mnt/data6/finn_plus_work/cpu_offload:/work"
[ -x rv32i/obj/Vtb ] || $D -w /work/riscv riscv-soft:1 bash -c "verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN --top-module tb -Ihw_rv32i hw/tb.v picorv32/picorv32.v -Mdir rv32i/obj -j 4 > rv32i/verilator.log 2>&1"
one() { t=$1; b=rv32i/$t; mkdir -p $b; cp build/$t/{rv_bench.c,dense.h,da_native.h,vectors.h} $b/
  $D -w /work/riscv/$b riscv-soft:1 bash -c "riscv64-unknown-elf-gcc -march=rv32i_zicsr_zicntr -mabi=ilp32 -O3 -ffreestanding -nostdlib -nostartfiles -msmall-data-limit=0 -Wl,--defsym=__stack_size=8192 -T ../../fw/link.ld -I../../fw ../../fw/start.S rv_bench.c ../../fw/rt.c -o fw.elf -lgcc && riscv64-unknown-elf-objcopy -O binary fw.elf fw.bin && riscv64-unknown-elf-objdump -d fw.elf | grep -c -w mul; riscv64-unknown-elf-nm -S fw.elf | grep -i -E ' run_dense| run_dan|mulsi3'" > $b/cc.log 2>&1
  python3 mkhex.py $b/fw.bin $b/fw.hex > /dev/null; $D -w /work/riscv/$b riscv-soft:1 ../obj/Vtb +hex=fw.hex > $b/sim.log 2>&1; echo "$t rc $? $(date "+%T")" >> rv32i/run.log; }
export -f one; export D R; printf "%s\n" "$@" | xargs -P 3 -I{} bash -c 'one {}'
