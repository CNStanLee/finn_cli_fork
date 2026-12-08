# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Locate where the node-by-node RTL simulation of a RadioML build departs from the Python execution of
the same hardware graph (the build's verification only compared the final output, which is off by 1-2
LSBs). Re-runs the node-by-node rtlsim from the saved models and per-node simulations of the build.

usage (FINN env, PYTHONPATH of the build's tree): python nodewise.py BUILD_DIR OUT_TXT
"""
import sys
from pathlib import Path

import numpy as np
from qonnx.core.modelwrapper import ModelWrapper

from finn.util.execution import execute_parent
from finn.util.verification import nodewise_verification

d = Path(sys.argv[1])
im = d / "output" / "intermediate_models"
parent_fn, child_fn = im / "dataflow_parent.onnx", im / "verify_node_by_node_rtlsim.onnx"
inp = np.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/inp.npy")
parent = ModelWrapper(str(parent_fn))
shape = parent.get_tensor_shape(parent.get_first_global_in())
x = inp[:1].reshape((1, *shape[1:]))
ctx = execute_parent(str(parent_fn), str(child_fn), x, return_full_ctx=True)
child = ModelWrapper(str(child_fn))
sdp = parent.get_nodes_by_op_type("StreamingDataflowPartition")[0]
child_inputs = {ci.name: ctx[sdp.input[i]] for i, ci in enumerate(child.graph.input) if child.get_initializer(ci.name) is None}
names = {co.name: sdp.output[i] for i, co in enumerate(child.graph.output)}
rows = nodewise_verification(child, child_inputs, ctx, sdp.name + "_", sys.argv[2], 1e-3, 1e-5,
                             header=f"Node-wise comparison of {d.name}\n", sim_name_map=names)
out = ctx[parent.get_first_global_out()]
print("output", out.ravel()[:24])
