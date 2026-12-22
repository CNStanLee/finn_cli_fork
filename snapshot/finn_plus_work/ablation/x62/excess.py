# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): what a wrong budget costs over the throughput target.  For every target with estimates of all five ratios, networks of the same predicted loss are pruned against the weights,
the operations and the price at the target; the cost of the first two and of one ratio everywhere is given relative to the third, as a mean over predicted losses -> excess.json"""
import glob, json, os, re
import numpy as np
from alloc import L, costs, X
Q = json.load(open("layer_loss_bn.json")); MS = (1, 2, 4, 8, 16); V = ("dense", "1of2", "1of4", "1of8", "1of16")
have = lambda v, t: os.path.exists(f"{X}{v}_{t}/output/report/estimate_layer_resources.json")
T = sorted({int(re.search(r"_(\d+)$", os.path.dirname(os.path.dirname(os.path.dirname(f)))).group(1)) for f in glob.glob(X + "1of4_*/output/report/estimate_layer_resources.json")})
T = [t for t in T if t <= 12000 and all(have(v, t) for v in V)]  # above 12,000 FPS the dense folding of FINN does not get faster than 16,384 cycles, which bounds every sparse unit
lam = lambda x, m: 0.0 if m == 1 else max(Q[x["name"]][str(m)], 0.0)
def curve(C, TC, ok):
    """points (predicted loss, cost) of the networks that minimise loss + multiplier * budget C, with the cost TC at the target"""
    P = {}
    for e in range(-1500, 400, 2):
        s = tuple(min((lam(x, m) + 10 ** (e / 100) * C[x["name"], m], m) for m in ok[x["name"]])[1] for x in L)
        if s not in P: P[s] = (sum(lam(x, m) for x, m in zip(L, s)), TC["fixed", 0] + sum(TC[x["name"], m] for x, m in zip(L, s)))
    return sorted(P.values()), P
W = np.linspace(.5, 1.4, 19); R = {}
for t in T:
    TC = costs(t); ok = {x["name"]: [m for m in MS if (m == 1 or str(m) in Q[x["name"]]) and (x["name"], m) in TC] for x in L}
    B = {"weights": {(x["name"], m): x["n"] / m for x in L for m in ok[x["name"]]}, "operations": {(x["name"], m): x["n"] * x["V"] / m for x in L for m in ok[x["name"]]}, "price": TC}
    Y = {}
    for n, C in B.items(): p, _ = curve(C, TC, ok); Y[n] = np.interp(W, [a for a, _ in p], [c for _, c in p])
    u = sorted((sum(lam(x, min(m, max(ok[x["name"]]))) for x in L), TC["fixed", 0] + sum(TC[x["name"], min(m, max(ok[x["name"]]))] for x in L)) for m in MS); Y["one ratio"] = np.interp(W, [a for a, _ in u], [c for _, c in u])
    R[t] = {n: dict(mean=float(np.mean(y / Y["price"] - 1)), lo=float(np.min(y / Y["price"] - 1)), hi=float(np.max(y / Y["price"] - 1))) for n, y in Y.items()}
    print(f"{t:6d} FPS  c " + "/".join(f"{200e6 / t / v:.0f}" for v in (1024, 256, 64, 16)) + "  " + "   ".join(f"{n} {100 * d['mean']:5.1f}% ({100 * d['lo']:.1f}..{100 * d['hi']:.1f})" for n, d in R[t].items() if n != "price"), "  missing", sum(5 - len(v) for v in ok.values()))
json.dump(R, open("excess.json", "w"), indent=1)
