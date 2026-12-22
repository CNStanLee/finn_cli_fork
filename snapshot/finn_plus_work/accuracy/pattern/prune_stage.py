# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""Lane-aligned 1:M with a ratio per stage (2026-12-22): the dense ResNet-18 pruned as by prune_pattern.py lane, but with M chosen by the
stage of a layer (its output channels 64, 128, 256, 512).  Does a zero cost less accuracy where a frame uses it only 16 times?
usage: prune_stage.py DENSE.onnx OUT.onnx M1 M2 M3 M4"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/x9-fused/src")
from finn.util.lane_nm import lane_nm_mask

src, out, ms = sys.argv[1], sys.argv[2], dict(zip((64, 128, 256, 512), map(int, sys.argv[3:7])))
model = onnx.load(src); init = {t.name: t for t in model.graph.initializer}; tot = kept = mt = mk = 0
for x in model.graph.node:
    k = x.input[0] if x.op_type == "Quant" else None
    if k not in init or len(init[k].dims) != 4 or init[k].dims[1] == 3: continue  # the first convolution and the classifier stay dense
    w = nh.to_array(init[k]); m = ms[w.shape[0]]; stride = 12 if w.shape[2] == 3 else 8; V = {64: 1024, 128: 256, 256: 64, 512: 16}[w.shape[0]]
    assert w[0].size % (stride * m) == 0, (k, w.shape, m)
    mask = lane_nm_mask(w, 1, m, stride); init[k].CopyFrom(nh.from_array((w * mask).astype(w.dtype), k))
    tot += w.size; kept += mask.sum(); mt += w.size * V; mk += mask.sum() * V; print(k, w.shape, f"1:{m} stride {stride} density {mask.mean():.4f}")
onnx.save(model, out); print("weights kept %.4f, multiplications kept %.4f" % (kept / tot, mk / mt))
