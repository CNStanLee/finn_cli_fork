"""Check the weights of an exported (Q)ONNX model against a lane N:M layer configuration.
Needs onnx and numpy only.

usage: check_onnx.py MODEL.onnx LAYERS.json N:M [--apply OUT.onnx]
  --apply  instead of checking, prune the model by magnitude to the pattern and save it
           (no retraining: only for trying the hardware flow, the accuracy will be poor)

The layers of the configuration are matched to the Conv / Gemm / MatMul nodes with constant
weights in graph order; a weight may reach its node through a Quant node.
"""
import json
import sys

import numpy as np
import onnx
from onnx import numpy_helper

from lane_nm import check_lane_nm, lane_nm_mask

model = onnx.load(sys.argv[1])
cfg = json.load(open(sys.argv[2]))["layers"]
n, m = (int(v) for v in sys.argv[3].split(":"))
out = sys.argv[sys.argv.index("--apply") + 1] if "--apply" in sys.argv else None
init = {i.name: i for i in model.graph.initializer}
producer = {o: node for node in model.graph.node for o in node.output}

weights = []
for node in model.graph.node:
    if node.op_type not in ("Conv", "Gemm", "MatMul") or len(node.input) < 2:
        continue
    name = node.input[1]
    if name not in init and name in producer and producer[name].op_type == "Quant":
        name = producer[name].input[0]
    if name in init:
        weights.append((node, name))
if len(weights) != len(cfg):
    sys.exit(f"the model has {len(weights)} layers with constant weights, the configuration lists {len(cfg)}")

bad = 0
for (node, name), layer in zip(weights, cfg):
    w = numpy_helper.to_array(init[name])
    if node.op_type == "MatMul":
        w = w.T  # (in, out) in the graph, (out, in) in the configuration
    if list(w.shape) != layer["weight_shape"]:
        sys.exit(f"{layer['layer']}: the model has a weight of shape {list(w.shape)}, the configuration {layer['weight_shape']}")
    if not layer["sparse"]:
        print(f"{layer['layer']:28s} dense   density {np.mean(w != 0):.2f}")
        continue
    s = layer["stride"][f"M={m}"]
    if out:
        w = w * lane_nm_mask(w, n, m, s)
        init[name].CopyFrom(numpy_helper.from_array((w.T if node.op_type == "MatMul" else w).astype(numpy_helper.to_array(init[name]).dtype), name))
    r = check_lane_nm(w, n, m, s)
    bad += not r["ok"]
    print(f"{layer['layer']:28s} {n}:{m} stride {s:2d}  density {r['density']:.2f}  most in a group {r['max_per_group']}  "
          f"fill {min(r['fill'].values()):.2f}  {'ok' if r['ok'] else 'NOT ' + sys.argv[3]}")
if out:
    onnx.save(model, out)
    print("pruned model written to", out)
sys.exit(1 if bad else 0)
