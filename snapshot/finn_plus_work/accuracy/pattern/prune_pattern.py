# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""What does aligning N:M sparsity to the SIMD lanes cost in accuracy? (2026-12-16) The same layers of the dense ResNet-18 pruned by
magnitude to the same density with another pattern:
  lane   N of M input words of a lane at the stride of the lane model (12, 8 for the 1x1 layers), as pareto/check/resnet18_1of4.onnx
  adj    N of M consecutive input channels, the conventional N:M (stride 1)
  unstr  the largest weights of the layer, no pattern
  chan   (2026-12-21, structured baseline for the journal version) whole input channels: N of M input channels of every layer, the
         ones of the largest L2 norm; every layer chooses its own channels, which favours this baseline (no residual coupling)
usage: prune_pattern.py DENSE.onnx OUT.onnx PATTERN N M"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/x9-fused/src")
from finn.util.lane_nm import lane_nm_mask

src, out, pat, n, m = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
model = onnx.load(src)
init = {t.name: t for t in model.graph.initializer}
names = [x.input[0] for x in model.graph.node if x.op_type == "Quant" and x.input[0] in init and len(init[x.input[0]].dims) >= 2]
for k in names:
    w = nh.to_array(init[k])
    if w.ndim != 4 or w.shape[1] == 3:  # first convolution and the classifier stay dense, as in the lane models
        continue
    stride = 1 if pat == "adj" else (12 if w.shape[2] == 3 else 8)
    if pat == "unstr":
        keep = np.zeros(w.size, bool)
        keep[np.argsort(-np.abs(w).ravel(), kind="stable")[: w.size * n // m]] = True
        mask = keep.reshape(w.shape)
    elif pat == "chan":
        norm = np.sqrt((w.astype(np.float64) ** 2).sum(axis=(0, 2, 3)))
        keep = np.zeros(w.shape[1], bool)
        keep[np.argsort(-norm, kind="stable")[: w.shape[1] * n // m]] = True
        mask = np.broadcast_to(keep[None, :, None, None], w.shape)
    else:
        mask = lane_nm_mask(w, n, m, stride)
    init[k].CopyFrom(nh.from_array((w * mask).astype(w.dtype), k))
    print(k, w.shape, pat, f"density {mask.mean():.3f}")
onnx.save(model, out)
