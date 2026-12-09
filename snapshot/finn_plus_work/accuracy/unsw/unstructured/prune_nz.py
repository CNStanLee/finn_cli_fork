# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Extra unstructured pruning of the FINN UNSW-NB15 MLP on top of its own zeros (HiPEAC Fig. 2, 2026-12-09): its
2-bit weights are ternary and already 61-97% zero per layer, so magnitude cannot rank them; a seeded random fraction F
of the nonzero weights of every hidden layer is removed (the 64x1 output layer is kept), then nm_finetune_unsw.py
fine-tunes with the resulting masks.
usage: python prune_nz.py DENSE.onnx OUT.onnx F [SEED]"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
f, seed = float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = np.random.default_rng(seed)
init = {i.name: i for i in m.graph.initializer}
for n in m.graph.node:
    if n.op_type == "Quant" and n.input[0] in init:
        w = numpy_helper.to_array(init[n.input[0]])
        if w.ndim < 2 or min(w.shape) == 1:
            continue
        nz = np.flatnonzero(w)
        drop = rng.choice(nz, int(round(f * nz.size)), replace=False)
        w2 = w.copy().ravel()
        w2[drop] = 0
        w2 = w2.reshape(w.shape).astype(w.dtype)
        init[n.input[0]].CopyFrom(numpy_helper.from_array(w2, n.input[0]))
        print(n.input[0], w.shape, f"zeros {1 - np.count_nonzero(w) / w.size:.3f} -> {1 - np.count_nonzero(w2) / w2.size:.3f}")
onnx.save(m, sys.argv[2])
