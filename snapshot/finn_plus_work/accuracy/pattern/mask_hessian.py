# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""Masks of other densities from the sensitivities that prune_hessian.py stored (2026-12-22), so that whole channels can be compared with the
1:4 pattern at equal accuracy and not only at equal density.  usage: mask_hessian.py DENSE.onnx TRACE.npz OUTPREFIX N M  (N of M channels kept)
Prints the share of the weights and of the multiplications of the masked layers that stays (output sizes 32, 16, 8, 4 of the four stages)."""
import sys
import numpy as np, onnx
from onnx import numpy_helper as nh

dense, trace, out, n, m = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
model = onnx.load(dense); z = np.load(trace); names = [str(x) for x in z["names"]]
init = {t.name: t for t in model.graph.initializer}
W = {k: nh.to_array(init[k]) for k in names}; S = {k: z[f"s{i}"] for i, k in enumerate(names)}
C = {k: W[k].shape[0] * W[k].shape[2] * W[k].shape[3] for k in names}
side = {k: 32 >> (int(k.split("layer")[1][0]) - 1) for k in names}


def write(keep, tag):
    o = onnx.ModelProto(); o.CopyFrom(model); q = {t.name: t for t in o.graph.initializer}
    for k in names:
        q[k].CopyFrom(nh.from_array((W[k] * keep[k][None, :, None, None]).astype(W[k].dtype), k))
    onnx.save(o, f"{out}_{tag}.onnx")
    w = sum(C[k] * keep[k].sum() for k in names) / sum(W[k].size for k in names)
    x = sum(C[k] * keep[k].sum() * side[k] ** 2 for k in names) / sum(W[k].size * side[k] ** 2 for k in names)
    print(f"{out}_{tag}: weights {w:.4f}, multiplications {x:.4f}, channels per layer " + " ".join(f"{keep[k].mean():.2f}" for k in names), flush=True)


kl = {}
for k in names:
    kl[k] = np.zeros(len(S[k]), bool); kl[k][np.argsort(-S[k], kind="stable")[: len(S[k]) * n // m]] = True
write(kl, "layer")
budget = sum(w.size for w in W.values()) * n // m; kg = {}; used = 0
for k in names:
    f = max(1, len(S[k]) // 16); kg[k] = np.zeros(len(S[k]), bool); kg[k][np.argsort(-S[k], kind="stable")[:f]] = True; used += f * C[k]
for s, k, c in sorted(((S[k][c] / C[k], k, c) for k in names for c in range(len(S[k])) if not kg[k][c]), key=lambda x: -x[0]):
    if used + C[k] <= budget:
        kg[k][c] = True; used += C[k]
write(kg, "global")
