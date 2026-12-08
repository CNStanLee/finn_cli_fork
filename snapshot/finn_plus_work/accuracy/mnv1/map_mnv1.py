# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Match the quantized weights of the Brevitas MobileNet-V1 4-bit model (pretrained release) with the conv/matmul
weights of the FINN graph (dense and 1:4), and check that lane_nm_mask on the Brevitas integer weights gives the
1:4 pattern of the hardware model."""
import json, os, sys
os.environ["TORCH_HOME"] = "/mnt/data6/finn_plus_work/accuracy/mnv1/torch_home"
sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff")
import numpy as np, onnx, torch
from onnx import numpy_helper
from brevitas_examples.imagenet_classification.models import model_with_cfg
from lane_nm import lane_nm_mask
model, cfg = model_with_cfg("quant_mobilenet_v1_4b", pretrained=None)
model.load_state_dict(torch.load("/mnt/data6/finn_plus_work/accuracy/mnv1/quant_mobilenet_v1_4b-0100a667.pth", map_location="cpu"))
model.eval()
layers = [(n, m) for n, m in model.named_modules() if hasattr(m, "quant_weight") and getattr(m, "weight", None) is not None]
bw = []
for n, m in layers:
    qw = m.quant_weight()
    w = (qw.value / qw.scale).detach().round().numpy()
    bw.append((n, w, tuple(qw.scale.shape)))
print(len(bw), "brevitas layers; first", [(n, w.shape, s) for n, w, s in bw[:3]])
cfgl = json.load(open("/mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff/layers_mobilenetv1_imagenet.json"))["layers"]
def finn_weights(path):
    g = onnx.load(path).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    out = []
    for nd in g.node:
        if nd.op_type in ("Conv", "MatMul") and nd.input[1] in init:
            w = init[nd.input[1]]
            out.append(w.T if nd.op_type == "MatMul" else w)
    return out
dense = finn_weights("/mnt/data6/prj/finn_cli_fork/models/mobilenetv1/mobilenetv1-w4a4_pre_post_tidy_opset-11.onnx")
sparse = finn_weights("/mnt/data6/finn_plus_work/pareto/check/mobilenetv1_1of4.onnx")
print(len(dense), "finn layers")
ok = True
for (n, w, s), fd, fs, c in zip(bw, dense, sparse, cfgl):
    same = w.shape == fd.shape and np.array_equal(w, fd)
    line = f"{c['layer']:22s} {n:28s} {str(w.shape):18s} scale {s} dense equal {same}"
    if c["sparse"]:
        keep = lane_nm_mask(w, 1, 4, c["stride"]["M=4"])
        line += f"  1:4 equal {np.array_equal(w * keep, fs)}"
        ok &= np.array_equal(w * keep, fs)
    ok &= same
    print(line)
print("ALL MATCH" if ok else "MISMATCH")
print("--- differences")
for (n, w, s), fd, fs, c in zip(bw, dense, sparse, cfgl):
    if w.shape != fd.shape: print(c["layer"], "shape", w.shape, fd.shape); continue
    d = w != fd
    if d.any():
        print(f"{c['layer']:22s} {int(d.sum()):6d} of {d.size:7d} differ; |diff| max {np.abs(w - fd).max():.0f}; "
              f"brevitas {np.unique(w[d])[:6]} finn {np.unique(fd[d])[:6]}; finn range {fd.min():.0f}..{fd.max():.0f}, brevitas {w.min():.0f}..{w.max():.0f}")
