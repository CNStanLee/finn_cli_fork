#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: U55C xclbin of the dense ResNet-18 at 12k FPS, the counterpart of r18_reorder_lr_12k_u55c for measured power.
# Runs alone: waits for the LeNet dense builds and the channel-pruning training. Only the node IPs of the packed FINN_TMP are restored.
set -u
P=/mnt/data6/finn_plus_work/paper_builds; cd $P
while systemctl --user is-active -q lenet-dense-full || systemctl --user is-active -q acc-chan; do sleep 60; done
[ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 30 ] || { echo "less than 30 GB on data6"; exit 1; }
[ -e r18_hls_12k/FINN_TMP ] || tar --zstd -xf r18_hls_12k/FINN_TMP.tar.zst -C r18_hls_12k --wildcards 'FINN_TMP/code_gen_ipgen_*' || { echo "restore failed"; exit 1; }
du -sh r18_hls_12k/FINN_TMP
FINN_WORKERS=2 ./run_u55c2.sh r18_hls_12k /mnt/data6/finn_plus_work/worktrees/x37
