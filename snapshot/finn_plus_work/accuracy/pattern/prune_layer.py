# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): lane-aligned 1:M with a ratio per layer: the dense ResNet-18 pruned as by prune_stage.py, but with one M for each of the 19 inner convolutions in the
order of the ONNX graph (the order of ablation/x62/sens.json).  M = 1 leaves a layer dense.  A single number stands for all layers; where the groups do not fit, M is halved.
usage: prune_layer.py DENSE.onnx OUT.onnx M1-M2-...-M19 | M"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/x9-fused/src")
from finn.util.lane_nm import lane_nm_mask

src, out, spec = sys.argv[1], sys.argv[2], list(map(int, sys.argv[3].split("-")))
model = onnx.load(src); init = {t.name: t for t in model.graph.initializer}; tot = kept = mt = mk = 0
layers = [x.input[0] for x in model.graph.node if x.op_type == "Quant" and x.input[0] in init and len(init[x.input[0]].dims) == 4 and init[x.input[0]].dims[1] != 3]
ms = spec * len(layers) if len(spec) == 1 else spec; assert len(ms) == len(layers) == 19
for k, m in zip(layers, ms):
    w = nh.to_array(init[k]); stride = 12 if w.shape[2] == 3 else 8; V = {64: 1024, 128: 256, 256: 64, 512: 16}[w.shape[0]]
    while w[0].size % (stride * m): m //= 2
    mask = lane_nm_mask(w, 1, m, stride) if m > 1 else np.ones_like(w)
    if m > 1: init[k].CopyFrom(nh.from_array((w * mask).astype(w.dtype), k))
    tot += w.size; kept += mask.sum(); mt += w.size * V; mk += mask.sum() * V; print(k, w.shape, f"1:{m} stride {stride} density {mask.mean():.4f}")
onnx.save(model, out); print("weights kept %.4f, multiplications kept %.4f" % (kept / tot, mk / mt))
