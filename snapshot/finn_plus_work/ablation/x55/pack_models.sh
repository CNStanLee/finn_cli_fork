#!/bin/bash
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# compress the intermediate models of the 195 folding sweeps of X55 one by one (zstd), compare, then remove the original
set -u
D=/mnt/data6/finn_plus_work/ablation/x55/sweep; n=0; b=0
while IFS= read -r -d '' f; do
	zstd -q -10 -T2 -k -f "$f" -o "$f.zst" && zstd -dcq "$f.zst" | cmp -s - "$f" && { b=$((b + $(stat -c %s "$f") - $(stat -c %s "$f.zst"))); rm "$f"; n=$((n+1)); }
done < <(find "$D" -type f -name '*.onnx' -size +1M -print0)
echo "$(date '+%F %T') $n models packed, $((b / 1000000)) MB freed" | tee -a /mnt/data6/finn_plus_work/ablation/x55/pack_models.log
