# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unstructured magnitude pruning of the FINN UNSW-NB15 MLP (2-bit weights) for the Proposed points of Fig. 2 (HiPEAC,
2026-12-09): the float weights in front of every weight Quant node lose the fraction S of smallest magnitudes (per
layer; the 64x1 output layer at most 50%), then nm_finetune_unsw.py fine-tunes with these masks.
usage: python prune_unsw.py DENSE.onnx OUT.onnx S"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
s = float(sys.argv[3])
init = {i.name: i for i in m.graph.initializer}
for n in m.graph.node:
    if n.op_type == "Quant" and n.input[0] in init:
        w = numpy_helper.to_array(init[n.input[0]])
        if w.ndim < 2:
            continue
        frac = min(s, 0.5) if min(w.shape) == 1 else s
        k = int(round(frac * w.size))
        thr = np.sort(np.abs(w).ravel())[k - 1] if k > 0 else -1
        w2 = np.where(np.abs(w) > thr, w, 0).astype(w.dtype)
        init[n.input[0]].CopyFrom(numpy_helper.from_array(w2, n.input[0]))
        print(n.input[0], w.shape, f"sparsity {1 - np.count_nonzero(w2) / w2.size:.3f}")
onnx.save(m, sys.argv[2])
