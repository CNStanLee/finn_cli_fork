# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): sensitivity of every layer of ResNet-18 to a lane-aligned 1:M pattern, tr(H_l) / (2 n_l) * sum of the squared weights that the mask removes
(layer-wise trace of the Hessian from prune_hessian.py), and its sum for the networks whose accuracy was measured.  -> sens.json"""
import json, sys
import numpy as np, onnx
from onnx import numpy_helper as nh
sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/x9-fused/src")
from finn.util.lane_nm import lane_nm_mask
P = "/mnt/data6/finn_plus_work/accuracy/pattern/"; z = np.load(P + "r18_hess_1of4.npz"); names = [str(x) for x in z["names"]]
init = {t.name: t for t in onnx.load("/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx").graph.initializer}
VS = {64: 1024, 128: 256, 256: 64, 512: 16}; MS = (1, 2, 4, 8, 16); L = []
for i, k in enumerate(names):
    w = nh.to_array(init[k]).astype(np.float64); tr = max(float(z[f"t{i}"].sum()), 0); S = 12 if w.shape[2] == 3 else 8; o = {}
    for m in MS:
        if w[0].size % (S * m): continue
        r = w * (1 - lane_nm_mask(w, 1, m, S)) if m > 1 else 0 * w; o[m] = [tr / (2 * w.size) * float((r ** 2).sum()), float((r ** 2).sum() / (w ** 2).sum())]
    L.append(dict(name=k, shape=w.shape, n=w.size, V=VS[w.shape[0]], stage=(64, 128, 256, 512).index(w.shape[0]), tr=tr, sens={m: v[0] for m, v in o.items()}, energy={m: v[1] for m, v in o.items()}))
json.dump(L, open("/mnt/data6/finn_plus_work/ablation/x62/sens.json", "w"), indent=1)
print("layer                                   n      V     trace  tr/n/V*1e6  sensitivity at 1:2 1:4 1:8 1:16   | removed energy")
for x in L: print(f"{x['name'][7:-7]:28s} {x['n']:9d} {x['V']:5d} {x['tr']:8.1f} {x['tr'] / x['n'] / x['V'] * 1e6:9.3f}  ", " ".join(f"{x['sens'].get(m, float('nan')):9.4f}" for m in MS[1:]), " | ", " ".join(f"{x['energy'].get(m, float('nan')):.3f}" for m in MS[1:]))
def tot(ms): return sum(x["sens"][ms[x["stage"]]] for x in L), 1 - sum(x["n"] * x["V"] / ms[x["stage"]] for x in L) / sum(x["n"] * x["V"] for x in L)
for t, ms, loss in (("1:4", (4, 4, 4, 4), .86), ("mix8", (4, 4, 4, 8), 1.28), ("early8", (8, 8, 8, 4), 2.59), ("1:8", (8, 8, 8, 8), 2.46), ("1-2-4-8", (1, 2, 4, 8), None), ("2-2-2-8", (2, 2, 2, 8), None), ("1:2", (2, 2, 2, 2), None)):
    s, g = tot(ms); print(f"{t:8s} sum of sensitivities {s:8.4f}  multiplications given up {g:.3f}  loss {loss}")
