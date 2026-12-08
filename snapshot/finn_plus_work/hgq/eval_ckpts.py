"""Validation and test accuracy and EBOPs of every checkpoint of a run (file names carry validation accuracy and EBOPs).
usage: eval_ckpts.py RUN unsw|mnist [MIN_VAL_ACC]"""
import os
import re
import sys
os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
import numpy as np
import torch
import keras
import hgq  # noqa: F401

torch.set_num_threads(4)
run, data = sys.argv[1], sys.argv[2]
floor = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if data == "unsw":
    u = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["test"]
    x, y = u[:, :-1].astype(np.float32), u[:, -1].astype(np.int64)
else:
    d = np.load("/mnt/data6/finn_plus_work/hgq/data/mnist.npz")
    x, y = (d["xte"].astype(np.float32) / 256.0)[..., None], d["yte"].astype(np.int64)
rows = []
for f in os.listdir(f"/mnt/data6/finn_plus_work/hgq/runs/{run}"):
    m = re.match(r"ep(\d+)-acc([\d.]+)-ebops(\d+)\.keras", f)
    if not m or float(m.group(2)) < floor:
        continue
    try:
        model = keras.models.load_model(f"/mnt/data6/finn_plus_work/hgq/runs/{run}/{f}", compile=False)
    except Exception as e:  # a file that is being written or was cut off
        continue
    if data == "mnist" and model.layers[0].padding != "same":
        continue
    p = np.asarray(model.predict(x, batch_size=8192, verbose=0))
    acc = float(((p[:, 0] > 0) == y).mean()) if data == "unsw" else float((p.argmax(1) == y).mean())
    rows.append((int(m.group(3)), int(m.group(1)), float(m.group(2)), acc, f))
for ebops, ep, va, te, f in sorted(rows):
    print(f"{ebops:9d} ep {ep:5d} val {va:.4f} test {te:.4f} {f}")
