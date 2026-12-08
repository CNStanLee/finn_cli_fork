# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Match the quantized weights of the finn-transformers RadioML model (PyTorch) with the MatMul weights of its
streamlined ONNX graph, so that the 1:4 pattern of the hardware model can be put on the PyTorch layers."""
import os
import sys

sys.path[:0] = ["/mnt/data6/finn_plus_work/envs/fxt_extra", "/mnt/data6/finn_plus_work/finn-transformers"]
os.chdir("/mnt/data6/finn_plus_work/finn-transformers")
import numpy as np
import onnx
import torch
import yaml
from onnx import numpy_helper

from radioml.model import Model

params = yaml.safe_load(open("radioml/params.yaml"))
model = Model(**params["model"])
model.load_state_dict(torch.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/model.pt",
                                 map_location="cpu"))
model.eval()
layers = [(n, m) for n, m in model.named_modules() if hasattr(m, "quant_weight") and hasattr(m, "weight")]
torch_w = {}
for n, m in layers:
    qw = m.quant_weight()
    w = (qw.value / qw.scale).detach().round().numpy()
    torch_w[n] = w.reshape(w.shape[0], -1)
    print("torch", n, tuple(m.weight.shape), "int range", w.min(), w.max())

base = "/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/streamlined.onnx"
sp = "/mnt/data6/finn_plus_work/pareto/rml/radioml_1of4_streamlined.onnx"
for path in (base, sp):
    g = onnx.load(path).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    print("==", os.path.basename(path))
    for node in g.node:
        if node.op_type == "MatMul" and node.input[1] in init:
            w = init[node.input[1]]
            wt = w.T  # MatMul weight is [in, out]
            match = [n for n, tw in torch_w.items() if tw.shape == wt.shape and np.array_equal(np.abs(tw) > 0, np.abs(wt) > 0) is not None
                     and (np.array_equal(tw, wt) or np.array_equal(tw, -wt))]
            near = [n for n, tw in torch_w.items() if tw.shape == wt.shape]
            frac = {n: float(np.mean(torch_w[n] == wt)) for n in near}
            print(node.name, w.shape, "zeros %.2f" % float(np.mean(w == 0)), "exact:", match, "agree:", {k: round(v, 3) for k, v in frac.items()})
