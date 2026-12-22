#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Package of the dense ResNet-18 at 12k FPS for the U55C board host.  The reference is that of r18_dense (same ONNX model, resnet18_w3a3_cifar100).
# The three CIFAR-100 files are not in the archive, the board host copies them from its r18_lr12k package (same SHA-256).
set -eu
U=/mnt/data6/finn_plus_work/board_power/u55c; X=/mnt/data6/finn_plus_work/paper_builds/r18_hls_12k_u55c/output/bitfile/finn-accel.xclbin
O=/mnt/data6/prj/finn_cli_fork/.drive_upload; D=$U/r18_dense12k; N=u55c_r18_dense12k_$(date +%Y%m%d)
[ -s "$X" ] || { echo "no xclbin at $X"; exit 1; }
[ "$(cat /mnt/data6/finn_plus_work/paper_builds/r18_hls_12k/model_path.txt)" = "$(cat /mnt/data6/finn_plus_work/paper_builds/r18_dense/model_path.txt)" ] || { echo "another ONNX model, the reference does not fit"; exit 1; }
mkdir -p "$D"; cp "$X" "$D/finn-accel.xclbin"; cp "$U/data/r18_dense_expected_f32.bin" "$D/expected_f32.bin"; cp "$U/data/r18_dense_ref.txt" "$D/reference.txt"; cp "$U/scripts/host.py" "$D/host.py"
for f in cifar100_test_labels.bin cifar100_test_nhwc_f32.sha256 cifar100_test_u8.bin; do cp "$U/data/$f" "$D/$f"; done
T="ResNet-18 W3A3 CIFAR-100, dense FINN+ baseline, 12k FPS target, the counterpart of r18_lr12k; same integer network as r18_finn of 2026-12-10"
cat > "$D/README.txt" <<R
r18_dense12k: $T
Platform xilinx_u55c_gen3x16_xdma_3_202210_1 (shell xdma_base_3), kernel clock 200 MHz unless the xclbin says otherwise.
Kernels: StreamingDataflowPartition_0 (input DMA), StreamingDataflowPartition_2 (output DMA), StreamingDataflowPartition_1 (the network).
The archive does not hold the test images: copy cifar100_test_labels.bin, cifar100_test_nhwc_f32.sha256 and cifar100_test_u8.bin from
r18_lr12k/ into r18_dense12k/, then sha256sum -c SHA256SUMS.
Run: ./run.sh under the U55C lock, with the card power sampled from before the load to after DONE.  Same day baselines: r18_null (needed) and, if
there is time, r18_lr12k, with 180 s idle between the runs, as on 2026-12-21.
Expected: about 11,000 frames/s, top-1 70.84 %, 0 mismatches, about 30 W more than the null design (Vivado estimate 30.8 W in total).
Reference: expected_f32.bin (see reference.txt).  Made $(date -u +%FT%TZ) on the build machine by board_power/u55c/scripts/make_dense12k.sh.
R
cat > "$D/run.sh" <<R
#!/bin/bash
# U55C board run of r18_dense12k ($T).
# Loads finn-accel.xclbin on the U55C and runs: 20 s idle (PHASE,LOADED), about 60 s active (PHASE,ACT_START to
# PHASE,ACT_END), 20 s idle, then prints FRAMES, MISMATCHES, RESULT and DONE. About 130 s in all plus the xclbin load.
# No argument: the run.  ./run.sh --selfcheck : checks the files and the pyxrt API only, the card is not touched.
cd "\$(dirname "\$0")" || exit 2
sha256sum -c SHA256SUMS --quiet || { echo "RESULT=FAIL checksum"; echo DONE; exit 3; }
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
exec /mnt/data6/envs/e2e/bin/python -u host.py --xclbin finn-accel.xclbin --expected expected_f32.bin "\$@"
R
chmod +x "$D/run.sh"; cd "$D"; sha256sum cifar100_test_labels.bin cifar100_test_nhwc_f32.sha256 cifar100_test_u8.bin expected_f32.bin finn-accel.xclbin host.py README.txt reference.txt run.sh > SHA256SUMS
python3 host.py --xclbin finn-accel.xclbin --expected expected_f32.bin --selfcheck | head -3 || true
cd "$U"; tar -czf "$O/$N.tar.gz" --exclude=cifar100_test_u8.bin --exclude=cifar100_test_labels.bin --exclude=cifar100_test_nhwc_f32.sha256 r18_dense12k
cd "$O"; split -b 6500000 -d "$N.tar.gz" "$N.tar.gz.part"
{ echo "$N.tar.gz in $(ls "$N".tar.gz.part* | wc -l) parts of at most 6,500,000 bytes."; echo "Reassemble: cat $N.tar.gz.part* > $N.tar.gz"; echo "Whole file: $(stat -c %s "$N.tar.gz") bytes, sha256 $(sha256sum "$N.tar.gz" | cut -d' ' -f1)"; echo "Parts:"; sha256sum "$N".tar.gz.part*; } > "$N.MANIFEST.txt"
cat "$N.MANIFEST.txt"
