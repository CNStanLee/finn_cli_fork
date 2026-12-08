# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Export a RadioML transformer state dict of finn-transformers to QONNX and streamline it with onnx-passes,
as the export and streamline stages of finn-transformers (radioml/dvc.yaml) do, into OUT_DIR/outputs/radioml/.

usage (venv /mnt/data6/finn_plus_work/envs/fxt): python export_rml.py MODEL.pt OUT_DIR
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = "/mnt/data6/finn_plus_work/finn-transformers"
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from brevitas.export import export_qonnx  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from attention import QuantMultiheadAttention  # noqa: E402
from radioml.dataset import get_datasets  # noqa: E402
from radioml.model import Model  # noqa: E402
from utils import patch_missing_affine_norms, seed  # noqa: E402

state, out = sys.argv[1], Path(sys.argv[2]).resolve() / "outputs" / "radioml"
out.mkdir(parents=True, exist_ok=True)
params = yaml.safe_load(open("radioml/params.yaml"))
seed(params["seed"])
model = Model(**params["model"])
model.load_state_dict(torch.load(state, map_location="cpu"))
model = patch_missing_affine_norms(model).eval()
exp = dict(params["export"])
for name, module in model.named_modules():
    if isinstance(module, QuantMultiheadAttention):
        module.split_heads = exp["split_heads"]
_, _, eval_data = get_datasets(path="/mnt/data6/datasets/radioml/GOLD_XYZ_OSC.0001_1024.hdf5", **params["dataset"])
inp, cls, _ = next(iter(DataLoader(eval_data, batch_size=exp["batch_size"], shuffle=True)))
with torch.no_grad():
    res = model(inp)
for k in ("format", "split_heads", "batch_size"):
    exp.pop(k)
export_qonnx(model, (inp,), str(out / "model.onnx"), **exp)
np.save(out / "inp.npy", inp.numpy())
np.save(out / "out.npy", res.numpy())
np.save(out / "cls.npy", cls.numpy())
env = dict(os.environ, PYTHONPATH=REPO)
subprocess.run([str(Path(sys.executable).parent / "onnx-passes"), "-c", f"{REPO}/radioml/passes.yaml", "-o",
                "outputs/radioml/streamlined.onnx", "outputs/radioml/model.onnx"],
               cwd=out.parent.parent, env=env, check=True)
print("streamlined model written to", out / "streamlined.onnx")
