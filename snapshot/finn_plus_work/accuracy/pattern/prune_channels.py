# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""Whole channels of the dense ResNet-18 at a given share of the weights that the network really uses (2026-12-22, review item C-W3).
A mask over the input channels alone leaves filters whose output nobody reads; effective.py removes them from the count, so that the baseline is compared at the
same number of weights as an N:M pattern.  Every layer chooses its own input channels, a filter stays as long as one later layer reads it.
  criterion  l2 (norm of the channel) or hess (sensitivity of Hessian-aware pruning, Yu et al., from the .npz of prune_hessian.py)
  scope      layer (the same share of the channels in every layer) or global (one ranking by criterion per weight, at least 1/16 of the channels of a layer)
usage: prune_channels.py DENSE.onnx HESSIAN.npz CRITERION SCOPE SHARE OUT.onnx"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

from effective import effective

src, npz, crit, scope, share, out = sys.argv[1:7]; share = float(share)
model = onnx.load(src); init = {t.name: nh.to_array(t) for t in model.graph.initializer}; z = np.load(npz, allow_pickle=True); names = [str(k) for k in z["names"]]
S = {k: z[f"s{i}"] if crit == "hess" else np.sqrt((init[k].astype(np.float64) ** 2).sum(axis=(0, 2, 3))) for i, k in enumerate(names)}
per = {k: init[k].shape[0] * init[k].shape[2] * init[k].shape[3] for k in names}
order = {k: np.argsort(-S[k], kind="stable") for k in names}
rank = sorted(((S[k][c] / (per[k] if crit == "hess" else np.sqrt(per[k])), k, c) for k in names for c in range(len(S[k]))), key=lambda x: -x[0])


def keep(x):  # x in 0..1: the share of the channels per layer, or the share of the common ranking
    if scope == "layer": return {k: order[k][: max(1, round(x * len(S[k])))] for k in names}
    kept = {k: set(order[k][: max(1, len(S[k]) // 16)].tolist()) for k in names}
    for _, k, c in rank[: round(x * len(rank))]: kept[k].add(int(c))
    return {k: np.array(sorted(v)) for k, v in kept.items()}


def masked(x):
    w = dict(init)
    for k, c in keep(x).items(): m = np.zeros(init[k].shape[1], bool); m[c] = True; w[k] = init[k] * m[None, :, None, None].astype(init[k].dtype)
    return w


lo, hi = 0.0, 1.0
for _ in range(16):
    x = (lo + hi) / 2; k, t, mk, mt = effective(model, masked(x)); lo, hi = (x, hi) if k / t < share else (lo, x)
w = masked(hi); k, t, mk, mt = effective(model, w)
for t_ in model.graph.initializer:
    if t_.name in S: t_.CopyFrom(nh.from_array(w[t_.name], t_.name))
onnx.save(model, out)
print(f"{out.split('/')[-1]}: x {hi:.4f}, nonzero {100 * sum((w[n] != 0).sum() for n in names) / sum(w[n].size for n in names):.1f}%, effective weights {100 * k / t:.1f}%, multiplications {100 * mk / mt:.1f}%")
