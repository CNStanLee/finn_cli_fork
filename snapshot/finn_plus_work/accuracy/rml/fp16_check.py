# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Does storing the RadioML inputs as float16 (as rml_nm.py does for training and validation) change the accuracy
of the dense model? Evaluates the shipped model on the evaluation split in float32 and rounded to float16."""
import sys
sys.argv = [sys.argv[0], "/mnt/data6/finn_plus_work/accuracy/rml/fp16_check"]
import rml_nm  # noqa: E402
import numpy as np, torch, yaml  # noqa: E402,E401
from radioml.dataset import get_datasets  # noqa: E402
from radioml.model import Model  # noqa: E402
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
params = yaml.safe_load(open("radioml/params.yaml"))
_, valid_ds, eval_ds = get_datasets(path=rml_nm.DATA, **params["dataset"])
(xe, ye, _), (xv, yv, _) = rml_nm.load_splits([(eval_ds, np.float32), (valid_ds, np.float32)])
m = Model(**params["model"])
m.load_state_dict(torch.load(f"{rml_nm.SHIPPED}/model.pt", map_location="cpu"))
m = m.cuda().eval()
@torch.no_grad()
def acc(x, y):
    p = torch.cat([m(x[k:k + 4096].cuda().float()).argmax(-1).cpu() for k in range(0, len(x), 4096)])
    return (p == y).float().mean().item() * 100
for name, x, y in (("eval", xe, ye), ("valid", xv, yv)):
    print(f"{name}: float32 {acc(x, y):.2f}%, float16 {acc(x.half(), y):.2f}%", flush=True)
