#!/bin/bash
# U55C board run of r18_lr12k (ResNet-18 CIFAR-100, lane-aligned 1:4 with input reordering (SIMD 36) and weight memories of up to 64 words in LUTRAM, FlowSparse, 12k FPS target; same integer network as r18_ours (reference bit-identical)).
# Loads finn-accel.xclbin on the U55C and runs: 20 s idle (PHASE,LOADED), about 60 s active (PHASE,ACT_START to
# PHASE,ACT_END), 20 s idle, then prints FRAMES, MISMATCHES, RESULT and DONE. About 130 s in all plus the xclbin load.
# No argument: the run.  ./run.sh --selfcheck : checks the files and the pyxrt API only, the card is not touched.
cd "$(dirname "$0")" || exit 2
sha256sum -c SHA256SUMS --quiet || { echo "RESULT=FAIL checksum"; echo DONE; exit 3; }
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
exec /mnt/data6/envs/e2e/bin/python -u host.py --xclbin finn-accel.xclbin --expected expected_f32.bin "$@"
