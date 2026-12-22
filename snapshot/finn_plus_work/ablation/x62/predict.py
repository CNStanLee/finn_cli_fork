# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62: accuracy lost by the trained lane-aligned networks against three predictors, the sum of the single-layer losses, the share of weights removed and the share of multiplications removed -> predict.json"""
import json, os
import numpy as np
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x62/"
Q = json.load(open(X + "layer_loss_bn.json")); L = json.load(open(X + "sens.json"))
def accs(v):
    o = []
    for s in range(3):
        q = f"{A}accuracy/pattern/r18_{v}_s{s}_ft.onnx.json"
        if os.path.exists(q): d = json.load(open(q)); o.append(d.get("final_test") or d.get("final") or [e["test"] for e in d["epochs"] if e.get("test")][-1])
    return o
DN = float(np.mean([74.34] + accs("dense"))); st = lambda *m: [m[x["stage"]] for x in L]; pr = lambda s: [int(z) for z in s.split("-")]
N = {"1:4": ([73.44, 73.57, 73.43], st(4, 4, 4, 4)), "4-4-4-8": (accs("lane_mix8"), st(4, 4, 4, 8)), "8-8-8-4": (accs("lane_early8"), st(8, 8, 8, 4)), "1:8": ([71.88] + accs("lane_1of8"), st(8, 8, 8, 8)), "1-2-4-8": (accs("lane_1248"), st(1, 2, 4, 8)),
     "px500": (accs("lane_px500"), pr("4-2-8-4-2-2-1-4-4-2-4-4-2-4-4-16-16-16-16")), "px12k": (accs("lane_px12k"), pr("8-8-16-16-2-4-2-4-8-2-4-4-2-4-4-8-8-8-16")), "pxops": (accs("lane_pxops"), pr("8-16-16-16-4-4-1-4-8-2-4-4-2-4-2-8-4-8-16"))}
R = {}
for n, (a, ms) in N.items():
    if not a: print("no accuracy yet for", n); continue
    s = sum(0 if m == 1 else Q[x["name"]].get(str(m), Q[x["name"]].get(str(m // 2))) for x, m in zip(L, ms)); w = sum(x["n"] / m for x, m in zip(L, ms)) / sum(x["n"] for x in L); o = sum(x["n"] * x["V"] / m for x, m in zip(L, ms)) / sum(x["n"] * x["V"] for x in L)
    R[n] = dict(lost=round(DN - float(np.mean(a)), 3), seeds=len(a), acc=[round(v, 2) for v in a], loss_sum=round(s, 3), weights=round(w, 4), operations=round(o, 4)); print(f"{n:8s}", R[n])
y = [r["lost"] for r in R.values()]
C = {k: round(float(np.corrcoef([r[k] for r in R.values()], y)[0, 1]), 3) for k in ("loss_sum", "weights", "operations")}; print("dense", round(DN, 3), "correlation with the points lost", C, "over", len(R), "networks")
json.dump(dict(dense=DN, networks=R, correlation=C), open(X + "predict.json", "w"), indent=1)
