# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""X10, second network (2026-12-17): UNSW-NB15 MLP (2 bit), the first three layers retrained under a pattern, on the CPU.
The dense model has only 9, 20 and 3 % nonzero weights in these layers, so N:M at 25 or 50 % density removes weights only because of the grouping: an unstructured mask of the same density removes none.
  pattern  dense | lane (lane_nm_mask, strides 15, 16, 16 as unsw/unsw_1of4.onnx) | adj (stride 1) | unstr (largest weights of the layer)
  regrow   the mask of the pattern is kept, weights that are zero at the start may come back inside it; nz: only the weights that are left stay (as unsw/ft_1of4.log)
  wlr      learning rate of the 2 bit weights relative to their quantizer scale; 0: the rate of the other parameters, as in unsw/run.sh (the scales are 27.8, 8.9, 9.1: at 0.003 these weights hardly move)
A tenth of the training file (fixed split) is held out: val. usage: one.py OUT.json PATTERN N M regrow|nz WLR SEED [EPOCHS]
2026-12-21, one_layer.py: which layer makes the conventional pattern lose? (the inputs of the first layer are the bits of encoded features, the neurons behind it have no order)
  adjfirst   stride 1 in the first layer, the lane strides behind it
  adjhidden  the lane stride in the first layer, stride 1 behind it
  adjperm    stride 1 on randomly permuted inputs in the first layer (the permutation comes from the seed), the lane strides behind it"""
import json, math, sys, time
import numpy as np, onnx, torch
import torch.nn.functional as F
from onnx import numpy_helper as nh
sys.path[:0] = ["/mnt/data6/finn_plus_work/accuracy", "/mnt/data6/finn_plus_work/worktrees/x9-fused/src"]
from nm_finetune_unsw import UnswNet, load  # noqa: E402
from finn.util.lane_nm import lane_nm_mask  # noqa: E402

out, pat, n, m, mode, wlr, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6]), int(sys.argv[7])
epochs = int(sys.argv[8]) if len(sys.argv) > 8 else 30
torch.set_num_threads(2); torch.manual_seed(seed)
DENSE = "/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx"
dense = onnx.load(DENSE); init = {t.name: nh.to_array(t) for t in dense.graph.initializer}
weights = [(x.input[0], x.input[1]) for x in dense.graph.node if x.op_type == "Quant" and x.input[0] in init and init[x.input[0]].ndim >= 2]
masks, left = {}, {}
for (k, _), stride in zip(weights, (15, 16, 16, None) if m < 8 else (15, 8, 8, None)):  # 64 inputs hold no group of 8 at stride 16
    w = init[k]
    if pat == "dense" or stride is None: continue
    if pat == "unstr":
        keep = np.zeros(w.size, bool); keep[np.argsort(-np.abs(w).ravel(), kind="stable")[: w.size * n // m]] = True; mask = keep.reshape(w.shape)
    else:
        first = k == weights[0][0]
        if pat == "adjperm" and first:
            q = np.random.default_rng(1000 + seed).permutation(w.shape[1]); mask = np.zeros(w.shape, bool); mask[:, q] = lane_nm_mask(w[:, q], n, m, 1)
        else:
            mask = lane_nm_mask(w, n, m, 1 if pat == "adj" or (pat == "adjfirst" and first) or (pat == "adjhidden" and not first) else stride)
    left[k] = [int((w != 0).sum()), int(((w * mask) != 0).sum())]
    masks[k] = (mask if mode == "regrow" else (w * mask) != 0).astype(np.float32)
logit = next(x.input[0] for x in dense.graph.node if x.op_type == "BipolarQuant")
x, y = load("train"); xte, yte = load("test")
p = torch.randperm(len(x), generator=torch.Generator().manual_seed(1234)); nv = len(x) // 10
xva, yva, xtr, ytr = x[p[:nv]], y[p[:nv]], x[p[nv:]], y[p[nv:]]
pos = ((1 - ytr.mean()) / ytr.mean()).view(1)
teacher = UnswNet(dense).eval(); net = UnswNet(dense, masks)

@torch.no_grad()
def acc(model, a, b, bal=False):
    model.eval(); o = torch.cat([model(a[k:k + 8192]) for k in range(0, len(a), 8192)]).view(-1) > 0
    return round((o.float() == b).float().mean().item() * 100, 3)

with torch.no_grad(): tz_all = torch.cat([teacher(xtr[k:k + 8192], keep=[logit])[logit] for k in range(0, len(xtr), 8192)]).view(-1)
log = dict(args=sys.argv[1:], nonzero_before_after=left, start_test=acc(net, xte, yte), dense_test=acc(teacher, xte, yte), epochs=[])
wk = {net.key[k]: float(init[s].ravel()[0]) for k, s in weights}
rest = [q for k, q in net.params.items() if k not in wk]
base = 0.003
groups = [dict(params=rest, lr=base)] + [dict(params=[net.params[k]], lr=(wlr * s if wlr else base)) for k, s in wk.items()]
opt = torch.optim.Adam(groups); steps = epochs * math.ceil(len(xtr) / 512)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1, div_factor=10, final_div_factor=100)
t0 = time.time()
for ep in range(epochs):
    net.train(); perm = torch.randperm(len(xtr)); tot = 0.0
    for k in range(0, len(xtr), 512):
        i = perm[k:k + 512]; z = net(xtr[i], keep=[logit])[logit].view(-1)
        loss = 0.5 * F.binary_cross_entropy_with_logits(z, ytr[i], pos_weight=pos) + 0.5 * F.binary_cross_entropy_with_logits(z, torch.sigmoid(tz_all[i]))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(i)
    log["epochs"].append([round(tot / len(xtr), 5), acc(net, xva, yva), acc(net, xte, yte)])
with torch.no_grad():
    nz = [int((torch.round((net.value(k) / wk[net.key[k]]).clamp(-1, 1)) != 0).sum()) for k, _ in weights]
log.update(val=log["epochs"][-1][1], test=log["epochs"][-1][2], nonzero_end=nz, seconds=round(time.time() - t0))
onnx.save(net.write_back(), out[:-5] + ".onnx"); json.dump(log, open(out, "w"))
print(out.split("/")[-1], "val", log["val"], "test", log["test"], "start", log["start_test"], "nonzero", nz, log["seconds"], "s", flush=True)
