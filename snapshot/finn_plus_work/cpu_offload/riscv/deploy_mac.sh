#!/bin/bash
# 2026-12-16: deployed images with the straight-line sparse kernel (mac) of the JSC model of Table I, as deploy/Lda (adder graph) and
# deploy/Ddense: Lmac on the RV32IM core, Lmac_i compiled for RV32I on the core without multiplier and divider. Place and route at 2.5 ns,
# vectorless power. Cycles per inference from the benchmark (mac/, rv32i/).
R=/mnt/data6/finn_plus_work/cpu_offload/riscv; cd $R
D="docker run --rm -u $(id -u):$(id -g) --cpuset-cpus=6-19 --memory=4g -v /mnt/data6/finn_plus_work/cpu_offload:/work"
for v in "Lmac rv32im_zicsr_zicntr hw" "Lmac_i rv32i_zicsr_zicntr hw_rv32i"; do set -- $v; d=deploy/$1; mkdir -p $d/viv_src; cp ../kernels/L_d1w8g_a4_s90_mac/dense.h $d/
  $D -w /work/riscv/$d riscv-soft:1 bash -c "riscv64-unknown-elf-gcc -march=$2 -mabi=ilp32 -O3 -ffreestanding -nostdlib -nostartfiles -msmall-data-limit=0 -Wl,--defsym=__stack_size=1024 -DKERNEL=dense_fn -DKERNEL_H='\"dense.h\"' -I. -T ../../fw/link.ld ../../fw/start.S ../../fw/deploy.c -o fw.elf -lgcc && riscv64-unknown-elf-objcopy -O binary fw.elf fw.bin && riscv64-unknown-elf-size -A fw.elf | grep -E '^\.(text|rodata|stack)' && riscv64-unknown-elf-objdump -d fw.elf | grep -c -w mul; riscv64-unknown-elf-nm fw.elf | grep _kernel_end" 2>&1 | grep -v warning
  K=$((0x$($D riscv-soft:1 riscv64-unknown-elf-nm /work/riscv/$d/fw.elf | awk '/ _kernel_end/{print $1}'))); W=$(( (K / 4 + 1023) / 1024 * 1024 )); echo "$1: image $K bytes, $W words"
  python3 mkhex.py $d/fw.bin $d/kernel.hex > /dev/null
  python3 - $1 $W $3 <<'P'
import re,sys
t,w,hw=sys.argv[1:]; R="/mnt/data6/finn_plus_work/cpu_offload/riscv/"
s=open(R+"deploy/Lda/viv_src/rv_soc_flat.v").read()
s=s.replace("MEM_WORDS = 3072",f"MEM_WORDS = {w}").replace("deploy/Lda/kernel.hex",f"deploy/{t}/kernel.hex")
if hw=="hw_rv32i":
    assert s.count(".ENABLE_FAST_MUL(1)")==1 and s.count(".ENABLE_DIV(1)")==1
    s=s.replace(".ENABLE_FAST_MUL(1)",".ENABLE_FAST_MUL(0)").replace(".ENABLE_DIV(1)",".ENABLE_DIV(0)")
open(R+f"deploy/{t}/viv_src/rv_soc_flat.v","w").write(s)
open(R+f"deploy/{t}/viv_src/files.txt","w").write(f"{R}picorv32/picorv32.v\n{R}deploy/{t}/viv_src/rv_soc_flat.v\n")
P
  /mnt/data6/finn_plus_work/latency/synth_pw.sh $d/ooc_2p5 rv_soc clk $R/$d/viv_src/files.txt 2.5 > $d/ooc_2p5.log 2>&1
done
