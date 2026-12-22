# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""Structured baseline with a second-order criterion (2026-12-22, review item C-W3): whole input channels of the dense ResNet-18, ranked by
the sensitivity of Hessian-aware pruning (Yu et al., HAP): S_c = tr(H_cc) / (2 p) * |w_c|^2, with the trace of the diagonal block of every
channel from Hutchinson's estimator over Rademacher vectors, cross entropy on the training set, batch-norm statistics frozen.
Two masks at the density of the other patterns (a quarter of the weights):
  layer    N of M input channels in every layer, as the magnitude baseline, only the ranking differs
  global   one ranking over all layers by sensitivity per weight, at least 1/16 of the channels of a layer, the same total number of weights
usage: prune_hessian.py DENSE.onnx OUTPREFIX N M [--probes 64] [--bs 128] [--threads 6]  -> OUTPREFIX_layer.onnx, OUTPREFIX_global.onnx, OUTPREFIX.npz"""
import argparse, sys, time
import numpy as np, onnx, torch, torch.nn.functional as F
from onnx import numpy_helper as nh
sys.path.insert(0, "/mnt/data6/finn_plus_work/accuracy")
from nm_finetune import OnnxNet, load, norm, augment

ap = argparse.ArgumentParser(); ap.add_argument("dense"); ap.add_argument("out"); ap.add_argument("n", type=int); ap.add_argument("m", type=int)
ap.add_argument("--probes", type=int, default=64); ap.add_argument("--bs", type=int, default=128); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--dev", default="cpu")
a = ap.parse_args(); torch.manual_seed(0); torch.set_num_threads(a.threads)
model = onnx.load(a.dense); net = OnnxNet(model).to(a.dev).eval()
init = {t.name: t for t in model.graph.initializer}
names = [x.input[0] for x in model.graph.node if x.op_type == "Quant" and x.input[0] in init and len(init[x.input[0]].dims) == 4 and init[x.input[0]].dims[1] != 3]  # the first convolution and the classifier stay dense
P = [net.params[net.key[k]] for k in names]
xtr, ytr = load("train"); tr = [torch.zeros(p.shape[1], dtype=torch.float64) for p in P]; hist = []; t0 = time.time()
for i in range(a.probes):
    idx = torch.randint(0, len(xtr), (a.bs,)); loss = F.cross_entropy(net(norm(augment(xtr[idx].to(a.dev)))), ytr[idx].to(a.dev))
    g = torch.autograd.grad(loss, P, create_graph=True); z = [torch.randint(0, 2, p.shape, device=p.device).to(p.dtype) * 2 - 1 for p in P]
    hz = torch.autograd.grad(sum((x * y).sum() for x, y in zip(g, z)), P)
    for t, h, y in zip(tr, hz, z): t += (h * y).sum(dim=(0, 2, 3)).double().cpu()
    hist.append([float(t.sum()) / (i + 1) for t in tr])
    if i % 8 == 7: print(f"probe {i + 1}, {time.time() - t0:.0f} s, trace of the first four layers " + " ".join(f"{v:.1f}" for v in hist[-1][:4]), flush=True)
W = {k: nh.to_array(init[k]) for k in names}; S, C = {}, {}
for k, t in zip(names, tr):
    w = W[k].astype(np.float64); p = w.shape[0] * w.shape[2] * w.shape[3]; S[k] = np.maximum(t.numpy() / a.probes, 0) / (2 * p) * (w ** 2).sum(axis=(0, 2, 3)); C[k] = p
np.savez(a.out + ".npz", hist=np.array(hist), names=np.array(names), **{f"s{i}": S[k] for i, k in enumerate(names)}, **{f"t{i}": t.numpy() / a.probes for i, t in enumerate(tr)})
def write(keep, tag):
    o = onnx.ModelProto(); o.CopyFrom(model); q = {t.name: t for t in o.graph.initializer}; kept = tot = 0
    for k in names:
        mask = np.broadcast_to(keep[k][None, :, None, None], W[k].shape); q[k].CopyFrom(nh.from_array((W[k] * mask).astype(W[k].dtype), k)); kept += mask.sum(); tot += mask.size
        print(tag, k, W[k].shape, f"channels {keep[k].sum()} of {len(keep[k])}")
    onnx.save(o, f"{a.out}_{tag}.onnx"); print(tag, f"density {kept / tot:.4f}", flush=True)
kl = {}
for k in names: kl[k] = np.zeros(len(S[k]), bool); kl[k][np.argsort(-S[k], kind="stable")[: len(S[k]) * a.n // a.m]] = True
write(kl, "layer")
budget = sum(w.size for w in W.values()) * a.n // a.m; kg = {}; used = 0
for k in names: f = max(1, len(S[k]) // 16); kg[k] = np.zeros(len(S[k]), bool); kg[k][np.argsort(-S[k], kind="stable")[:f]] = True; used += f * C[k]
for s, k, c in sorted(((S[k][c] / C[k], k, c) for k in names for c in range(len(S[k])) if not kg[k][c]), key=lambda x: -x[0]):
    if used + C[k] <= budget: kg[k][c] = True; used += C[k]
write(kg, "global")
