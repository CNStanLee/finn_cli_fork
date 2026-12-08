# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare a streamlined RadioML model (export_rml.py output, MultiThreshold form as FINN+ builds it) with the PyTorch
model it came from on N evaluation frames: class agreement and the largest logit difference.

usage (venv fxt): python stream_vs_torch.py MODEL.pt STREAMLINED.onnx [N=500]
"""
import os
import sys
sys.path[:0] = ["/mnt/data6/finn_plus_work/finn-transformers"]
state, onnx_path = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
os.chdir("/mnt/data6/finn_plus_work/finn-transformers")
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnx_ir as ir  # noqa: E402
import onnx_passes.ops  # noqa: E402,F401
import torch  # noqa: E402
import yaml  # noqa: E402
from onnx_passes.passes.runtime import evaluate_model  # noqa: E402
from radioml.model import Model  # noqa: E402
from utils import patch_missing_affine_norms  # noqa: E402

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
params = yaml.safe_load(open("radioml/params.yaml"))
m = Model(**params["model"])
m.load_state_dict(torch.load(state, map_location="cpu"))
m = patch_missing_affine_norms(m).eval()
d = np.load("/mnt/data6/finn_plus_work/accuracy/rml/eval2000.npz")
x, y = d["x"][:n].astype(np.float32).reshape(n, 1, 1024, 2), d["y"][:n]
with torch.no_grad():
    zt = m(torch.from_numpy(x)).numpy()
g = ir.from_proto(onnx.load(onnx_path))
zs = np.concatenate([evaluate_model(g, [x[i:i + 1]], providers=["CPUExecutionProvider"])[0][0].reshape(1, -1)
                     for i in range(n)])
err = np.abs(zs - zt).max(1)
print(f"{n} frames: class equal {np.mean(zs.argmax(1) == zt.argmax(1)) * 100:.2f}%, "
      f"max logit difference {err.max():.4f} (frames above 0.5: {(err > 0.5).sum()}), "
      f"accuracy torch {np.mean(zt.argmax(1) == y) * 100:.2f}% streamlined {np.mean(zs.argmax(1) == y) * 100:.2f}%")
