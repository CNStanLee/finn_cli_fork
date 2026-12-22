#!/bin/bash
# build_fw.sh <rv_dense|rv_ours> [VN=8] : board firmware for the PicoRV32 SoC (see board.c), built in the local docker
# image riscv-soft:1 with the compiler options of cpu_offload/riscv/run_rv.sh. First the ORIGINAL deployed program
# (fw/deploy.c) is rebuilt and compared with the deployed fw.bin, to make sure the options are the deployed ones.
# Products in designs/<name>/fw: fw.elf, fw.bin, kernel.hex (memory image for rv_soc.v), vectors.h, sizes.txt
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
NAME=${1:?rv_dense|rv_ours}; VN=${2:-8}
RV=/mnt/data6/finn_plus_work/cpu_offload/riscv
# per-case options added 2026-12-18 (defaults = the options of rv_dense / rv_ours): MARCH of the board image and of the
# deploy check; DEPRT = rt.c if the deployed image was linked with it (Lmac / Lmac_i were built by deploy_mac.sh without it)
MARCH=rv32im_zicsr_zicntr; DEPRT=rt.c
case $NAME in
rv_dense) DEP=$RV/deploy/Ddense; KH=dense.h;     KFN=dense_fn; NET=D_w8a4_dense;   MEM_WORDS=2048 ;;
rv_ours)  DEP=$RV/deploy/Lda;    KH=da_native.h; KFN=da_fn;    NET=L_d1w8g_a4_s90; MEM_WORDS=3072 ;;
rv_mac)   DEP=$RV/deploy/Lmac;   KH=dense.h;     KFN=dense_fn; NET=L_d1w8g_a4_s90; MEM_WORDS=3072; DEPRT= ;;
rv_mac_i) DEP=$RV/deploy/Lmac_i; KH=dense.h;     KFN=dense_fn; NET=L_d1w8g_a4_s90; MEM_WORDS=3072; DEPRT=; MARCH=rv32i_zicsr_zicntr ;;
# rv_csr: the pointer-walked CSR loop kernel (emit_csr.py csrp) of the same model; never deployed (no fw.bin to compare),
# MEM_WORDS: the rule of deploy_mac.sh (image + stack rounded up to 1024 words) gives 1024 for deploy.c (932 words) but
# the board image (+ 8 vectors, rt.c) needs 1180 words, so 2048
rv_csr)   DEP=/mnt/data6/finn_plus_work/cpu_offload/kernels/L_d1w8g_a4_s90_csrp; KH=dense.h; KFN=dense_fn; NET=L_d1w8g_a4_s90; MEM_WORDS=2048; DEPRT= ;;
*) echo "unknown $NAME"; exit 1 ;;
esac
OUT=$ROOT/designs/$NAME/fw; rm -rf "$OUT"; mkdir -p "$OUT"
cp "$DEP/$KH" "$RV/fw/start.S" "$RV/fw/link.ld" "$RV/fw/rt.c" "$RV/fw/rt.h" "$RV/fw/deploy.c" "$HERE/board.c" "$OUT/"
python3 - "/mnt/data6/finn_plus_work/cpu_offload/kernels/$NET/vectors.bin" "$OUT" "$VN" <<'PY'
import struct, sys
b = open(sys.argv[1], "rb").read()
n, ni, no = struct.unpack("<3i", b[:12])
vn = int(sys.argv[3])
X = [struct.unpack(f"<{ni}i", b[12 + 4 * ni * k:12 + 4 * ni * (k + 1)]) for k in range(vn)]
off = 12 + 4 * n * ni
Y = [struct.unpack(f"<{no}i", b[off + 4 * no * k:off + 4 * no * (k + 1)]) for k in range(vn)]
assert ni == 16 and no == 5, (ni, no)
out = sys.argv[2]
open(out + "/vectors.h", "w").write(
    f"// the first {vn} of the {n} JSC test vectors of kernels/.../vectors.bin (int32 inputs)\n#pragma once\n#include <stdint.h>\n"
    f"#define VN {vn}\nstatic const int32_t VX[VN][16] = {{\n" + "".join("    {" + ", ".join(map(str, r)) + "},\n" for r in X) + "};\n")
open(out + "/expected.mem", "w").write("".join(f"{v & 0xFFFFFFFF:08x}\n" for r in Y for v in r))
open(out + "/inputs.txt", "w").write("".join(" ".join(map(str, r)) + "\n" for r in X))
print(f"vectors.h: {vn} of {n} vectors; expected.mem: {vn * no} words (the integer network's outputs from vectors.bin)")
PY
GCC="riscv64-unknown-elf-gcc -march=$MARCH -mabi=ilp32 -O3 -ffreestanding -nostdlib -nostartfiles -msmall-data-limit=0 -Wl,--defsym=__stack_size=1024 -T link.ld -I."
docker run --rm --network none -u "$(id -u):$(id -g)" --cpuset-cpus=10-19 --memory=4g -v "$OUT":/work -w /work riscv-soft:1 bash -c "
  set -e
  $GCC -DKERNEL_H='\"$KH\"' -DKERNEL=$KFN start.S deploy.c $DEPRT -o deploy_check.elf -lgcc
  riscv64-unknown-elf-objcopy -O binary deploy_check.elf deploy_check.bin
  $GCC -DKERNEL_H='\"$KH\"' -DKERNEL=$KFN start.S board.c rt.c -o fw.elf -lgcc
  riscv64-unknown-elf-objcopy -O binary fw.elf fw.bin
  riscv64-unknown-elf-size -A fw.elf | grep -E '^\.(text|rodata|data|bss|stack) ' > sizes.txt
  riscv64-unknown-elf-nm fw.elf | grep -E ' _kernel_end| _stack_top' >> sizes.txt
  riscv64-unknown-elf-nm deploy_check.elf | grep -E ' _kernel_end' | sed 's/_kernel_end/_kernel_end_of_deploy_check/' >> sizes.txt
"
if [ ! -f "$DEP/fw.bin" ]; then echo "no deployed fw.bin in $DEP: nothing to compare the deploy.c rebuild with"
elif cmp -s "$OUT/deploy_check.bin" "$DEP/fw.bin"; then echo "deploy.c rebuilt with these options is byte-identical to the deployed fw.bin"
else echo "WARNING: deploy.c rebuilt here differs from the deployed fw.bin ($(stat -c %s "$OUT/deploy_check.bin") vs $(stat -c %s "$DEP/fw.bin") bytes)"; fi
KEND=$((16#$(awk '/ _kernel_end$/{print $1}' "$OUT/sizes.txt")))
python3 "$RV/mkhex.py" "$OUT/fw.bin" "$OUT/kernel.hex"
echo "image + stack: $KEND bytes = $(( (KEND + 3) / 4 )) words of $MEM_WORDS (MEM_WORDS of the deployed SoC)"
[ $(( (KEND + 3) / 4 )) -le $MEM_WORDS ] || { echo "ERROR: does not fit the deployed memory size"; exit 1; }
cat "$OUT/sizes.txt"
