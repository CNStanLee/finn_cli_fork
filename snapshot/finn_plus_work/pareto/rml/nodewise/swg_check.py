# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Is the deviation of the depthwise sliding window in front of the average pool of the RadioML transformer a
different element order (undone by the pool) or a different value? usage: python swg_check.py BUILD_DIR"""
import sys
from pathlib import Path

import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn.core.onnx_exec import execute_onnx
from finn.util.verification import despecialize_model

im = Path(sys.argv[1]) / "output" / "intermediate_models"
child = ModelWrapper(str(im / "verify_node_by_node_rtlsim.onnx"))
x = np.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/inp.npy")[:1]
x = x.reshape(child.get_tensor_shape(child.graph.input[0].name))
ref = execute_onnx(despecialize_model(child), {child.graph.input[0].name: x}, return_full_exec_context=True)
swg = child.get_node_from_name("ConvolutionInputGenerator_rtl_1")
pool = child.get_node_from_name("Pool_hls_0")
ctx = dict(ref)
getCustomOp(swg).execute_node(ctx, child.graph)
a, b = ctx[swg.output[0]], ref[swg.output[0]]
print("window: shape", a.shape, "same values", np.array_equal(a, b), "same multiset", np.array_equal(np.sort(a.ravel()), np.sort(b.ravel())))
# chain the simulated window into the simulated pool, the way the hardware is connected
pin = pool.input[0]
src = [n for n in child.graph.node if pin in n.output][0]
print("pool input comes from", src.name, src.op_type)
ctx2 = dict(ref)
ctx2[pin] = ctx[swg.output[0]] if src is swg else ctx[swg.output[0]]
getCustomOp(pool).execute_node(ctx2, child.graph)
d = np.abs(ctx2[pool.output[0]] - ref[pool.output[0]])
print("pool fed the simulated window: mismatches", int((d > 1e-3).sum()), "of", d.size, "max", d.max())
