#!/bin/bash
# Copyright (C) 2026, Changhong Li
# Package for one U55C board run. usage: make_pkg.sh <package name> <xclbin> <build name | null> "<description>"
# The package is self-contained: xclbin, host program, stimulus, reference, run.sh, README.txt, SHA256SUMS.
set -e
name=$1; xclbin=$2; build=$3; desc=$4
U=/mnt/data6/finn_plus_work/board_power/u55c; P=$U/$name
mkdir -p "$P"
cp "$xclbin" "$P/finn-accel.xclbin"
cp $U/scripts/host.py $U/data/cifar100_test_u8.bin $U/data/cifar100_test_labels.bin $U/data/cifar100_test_nhwc_f32.sha256 "$P/"
if [ "$build" = null ]; then
  args="--null"
else
  cp "$U/data/${build}_expected_f32.bin" "$P/expected_f32.bin"; cp "$U/data/${build}_ref.txt" "$P/reference.txt"
  args="--expected expected_f32.bin"
fi
cat > "$P/run.sh" <<EOF
#!/bin/bash
# U55C board run of $name ($desc).
# Loads finn-accel.xclbin on the U55C and runs: 20 s idle (PHASE,LOADED), about 60 s active (PHASE,ACT_START to
# PHASE,ACT_END), 20 s idle, then prints FRAMES, MISMATCHES, RESULT and DONE. About 130 s in all plus the xclbin load.
# No argument: the run.  ./run.sh --selfcheck : checks the files and the pyxrt API only, the card is not touched.
cd "\$(dirname "\$0")" || exit 2
sha256sum -c SHA256SUMS --quiet || { echo "RESULT=FAIL checksum"; echo DONE; exit 3; }
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
exec /mnt/data6/envs/e2e/bin/python -u host.py --xclbin finn-accel.xclbin $args "\$@"
EOF
chmod +x "$P/run.sh"
cat > "$P/README.txt" <<EOF
$name: $desc
Platform xilinx_u55c_gen3x16_xdma_3_202210_1 (shell xdma_base_3), kernel clock 200 MHz unless the xclbin says otherwise.
Kernels: StreamingDataflowPartition_0 (input DMA), StreamingDataflowPartition_2 (output DMA)$( [ "$build" = null ] || echo ", StreamingDataflowPartition_1 (the network)" ).
Run: ./run.sh under the U55C lock, with the card power sampled from before the load to after DONE.
Pre-check without the card: ./run.sh --selfcheck
Stimulus: the 10000 CIFAR-100 test images (cifar100_test_u8.bin), normalised by host.py; the SHA-256 of the resulting
float32 stream is checked against the build machine's. $( [ "$build" = null ] && echo "Null run: the stimulus is copied through the two DMAs at full rate and compared." || echo "Reference: expected_f32.bin (see reference.txt)." )
Made $(date -u +%Y-%m-%dT%H:%M:%SZ) on the build machine by board_power/u55c/scripts/make_pkg.sh.
EOF
( cd "$P" && rm -f SHA256SUMS && sha256sum $(ls | grep -v SHA256SUMS) > SHA256SUMS )
du -sh "$P" | cut -f1; ( cd "$P" && cat SHA256SUMS | cut -c1-16,65- )
