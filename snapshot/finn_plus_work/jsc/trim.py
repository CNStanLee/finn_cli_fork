"""Greedy per-neuron and per-feature precision trimming of an integer network (train.py):
drop low bits of an input feature or of a neuron's activation while the accuracy on held-out
training data stays within a budget. The trimmed bits make the adders of the next layer narrower.

usage: trim.py NAME OUT [BUDGET_PERCENT=0.15]
"""
import json
import sys
import numpy as np

name, out = sys.argv[1], sys.argv[2]
budget = float(sys.argv[3]) / 100 if len(sys.argv) > 3 else 0.0015
J = "/mnt/data6/finn_plus_work/jsc"
net = dict(np.load(f"{J}/nets/{name}.npz"))
info = json.load(open(f"{J}/nets/{name}.json"))
ib, fi, ab, L = int(net["ib"]), int(net["fi"]), int(net["ab"]), int(net["n"])
W = [net[f"w{i}"].astype(np.int64) for i in range(L)]
B = [net[f"b{i}"].astype(np.int64) for i in range(L)]
S = [int(s) for s in net["shifts"]]
d = np.load(f"{J}/data/jsc.npz")


def quant_in(x):
    return np.clip(np.round(x.astype(np.float64) * 2**fi), -(2 ** (ib - 1)), 2 ** (ib - 1) - 1).astype(np.int64)


xv, yv = quant_in(d["xtr"][-120000:]), d["ytr"][-120000:]
xt, yt = quant_in(d["xte"]), d["yte"]
T = [np.zeros(W[0].shape[1], dtype=np.int64)] + [np.zeros(W[i].shape[0], dtype=np.int64) for i in range(L - 1)]  # input, then hidden layers


def forward(x, T):
    v = (x >> T[0]) << T[0]
    for i in range(L):
        v = v @ W[i].T + B[i]
        if i < L - 1:
            t = T[i + 1]
            sh = S[i] + t
            v = np.clip((v + (1 << (sh - 1))) >> sh, 0, (2**ab - 1) >> t) << t
    return v


def acc(x, y, T):
    return float((forward(x, T).argmax(1) == y).mean())


base = acc(xv, yv, T)
cur = base
fan = [np.count_nonzero(W[0], axis=0)] + [np.count_nonzero(W[i + 1], axis=0) for i in range(L - 1)]
cands = sorted(((int(fan[l][j]), l, j) for l in range(L) for j in range(len(T[l])) if fan[l][j] > 0), reverse=True)
for rnd in range(4):
    changed = 0
    for f, l, j in cands:
        limit = ib - 2 if l == 0 else ab - 1
        if T[l][j] >= limit:
            continue
        T[l][j] += 1
        a = acc(xv, yv, T)
        if a >= cur - budget / 25 and a >= base - budget:
            cur, changed = a, changed + 1
        else:
            T[l][j] -= 1
    if not changed:
        break
net["in_trim"] = T[0]
for i in range(L - 1):
    net[f"trim{i}"] = T[i + 1]
np.savez(f"{J}/nets/{out}.npz", **net)
info.update(name=out, trimmed_from=name, acc_int=acc(xt, yt, T), acc_untrimmed=info["acc_int"], in_trim=T[0].tolist(), trims=[t.tolist() for t in T[1:]],
            mean_act_bits=[float(np.mean(ab - t[f > 0])) for t, f in zip(T[1:], fan[1:])], mean_in_bits=float(np.mean(ib - T[0][fan[0] > 0])))
json.dump(info, open(f"{J}/nets/{out}.json", "w"), indent=1)
print(json.dumps({k: info[k] for k in ("name", "acc_untrimmed", "acc_int", "mean_in_bits", "mean_act_bits", "in_trim")}))
