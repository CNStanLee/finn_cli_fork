# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): how well three predictors order the fine-tuned networks: multiplications given up, the second-order estimate, and the loss of pruning one layer alone (layer_loss_bn.json)."""
import glob, json
import numpy as np
L = json.load(open("sens.json")); Q = json.load(open("layer_loss_bn.json")); P = "/mnt/data6/finn_plus_work/accuracy/pattern/"
def fin(v): 
    r = []
    for f in sorted(glob.glob(f"{P}r18_{v}_s*_ft.onnx.json")):
        j = json.load(open(f)); r.append(j.get("final_test") or j.get("final") or [e["test"] for e in j["epochs"] if e.get("test")][-1])
    return r
D = np.mean(fin("dense") + [74.34]) if fin("dense") else 74.34
S = {"1:4": ((4, 4, 4, 4), [73.44, 73.57, 73.43]), "4-4-4-8": ((4, 4, 4, 8), fin("lane_mix8")), "8-8-8-4": ((8, 8, 8, 4), fin("lane_early8")), "1:8": ((8, 8, 8, 8), [71.88] + fin("lane_1of8")), "1-2-4-8": ((1, 2, 4, 8), fin("lane_1248"))}
def one(x, m): return Q[x["name"]].get(str(m), float("nan")) if m > 1 and x["name"] in Q else (0 if m == 1 else float("nan"))
for k, (ms, a) in S.items():
    if not a: continue
    mu = 1 - sum(x["n"] * x["V"] / ms[x["stage"]] for x in L) / sum(x["n"] * x["V"] for x in L); h = sum(x["sens"][str(ms[x["stage"]])] for x in L); o = sum(one(x, ms[x["stage"]]) for x in L)
    print(f"{k:8s} loss {D - np.mean(a):5.2f} ({len(a)} seeds)  given up {mu:.3f}  second order {h:.3f}  one layer alone {o:.3f}")
print("layer                     n/1e3    V  one-shot loss per million multiplications given up at 1:4")
for x in L:
    if x["name"] in Q: print(f"{x['name'][7:-7]:22s} {x['n'] / 1e3:7.0f} {x['V']:5d}  {one(x, 4) / (x['n'] * x['V'] * .75 / 1e6) * 1e3:8.3f}e-3   per million zeros {one(x, 4) / (x['n'] * .75 / 1e6):7.3f}")
