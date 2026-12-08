# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Node-by-node RTL simulation of a RadioML build with every node fed the Python reference of its inputs,
so that a node deviates only by itself (the build's node-by-node check feeds each node the simulated output of
its predecessor, so one deviating node makes every later node deviate as well).

usage (FINN env, PYTHONPATH of the build's tree, simulator kernel on LD_LIBRARY_PATH):
    python isolate.py BUILD_DIR OUT_TXT
"""
import sys
from pathlib import Path

import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn.core.onnx_exec import execute_onnx
from finn.util.verification import despecialize_model

d = Path(sys.argv[1])
im = d / "output" / "intermediate_models"
parent = ModelWrapper(str(im / "dataflow_parent.onnx"))
child = ModelWrapper(str(im / "verify_node_by_node_rtlsim.onnx"))
inp = np.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/inp.npy")
shape = parent.get_tensor_shape(parent.get_first_global_in())
x = inp[:1].reshape((1, *shape[1:]))
# the dataflow partition is the first node of the parent: its input is the input of the network
sdp = parent.graph.node[0]
assert sdp.op_type == "StreamingDataflowPartition" and sdp.input[0] == parent.get_first_global_in()
child_inputs = {child.graph.input[0].name: x}
ref = execute_onnx(despecialize_model(child), child_inputs, return_full_exec_context=True)

lines = [f"Each node fed the Python reference of its inputs: {d.name}", "",
         f"{'Node':40s} {'Op':32s} {'Elements':>9s} {'Mismatch':>9s} {'MaxAbsErr':>10s}"]
for node in child.graph.node:
    if node.op_type.startswith(("StreamingFIFO", "StreamingDataWidthConverter")):
        continue
    ctx = {k: v for k, v in ref.items()}
    for o in node.output:
        ctx[o] = np.zeros_like(ref[o])
    getCustomOp(node).execute_node(ctx, child.graph)
    for o in node.output:
        diff = np.abs(ctx[o].astype(np.float64) - ref[o].astype(np.float64))
        mism = int((diff > 1e-3).sum())
        lines.append(f"{node.name:40s} {node.op_type:32s} {diff.size:9d} {mism:9d} {diff.max():10.4g}")
        print(lines[-1], flush=True)
Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
