# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): what a network is pruned against.  Ratios per layer at the same predicted loss for four budgets (weights, operations, and the estimated cost at 500 and at 12,000 FPS),
and their cost at both targets relative to 1:4 everywhere.  usage: budgets.py [--proxy second|bn|eval] [--loss <value, default that of 1:4>] [--m 1,2,4,8,16] [--write]"""
import argparse, json
from alloc import L, costs
ap = argparse.ArgumentParser(); ap.add_argument("--proxy", default="bn"); ap.add_argument("--loss", type=float); ap.add_argument("--m", default="1,2,4,8,16"); ap.add_argument("--write", action="store_true"); a = ap.parse_args()
ms = tuple(map(int, a.m.split(","))); X = "/mnt/data6/finn_plus_work/ablation/x62/"
Q = None if a.proxy == "second" else json.load(open(X + {"bn": "layer_loss_bn.json", "eval": "layer_loss.json"}[a.proxy]))
def lam(x, m):
    if m == 1: return 0.0
    return x["sens"][str(m)] if Q is None else max(Q[x["name"]][str(m)], 0.0)
TC = {t: costs(t) for t in (500, 12000)}
ok = {x["name"]: [m for m in ms if (m == 1 or str(m) in x["sens"] and (Q is None or str(m) in Q.get(x["name"], {}))) and all((x["name"], m) in C for C in TC.values())] for x in L}
B = {"weights": {(x["name"], m): x["n"] / m for x in L for m in ok[x["name"]]}, "operations": {(x["name"], m): x["n"] * x["V"] / m for x in L for m in ok[x["name"]]}, "cost at 500": TC[500], "cost at 12,000": TC[12000]}
u = {x["name"]: 4 for x in L}
def loss(s): return sum(lam(x, s[x["name"]]) for x in L)
def cost(t, s): return TC[t]["fixed", 0] + sum(TC[t][x["name"], s[x["name"]]] for x in L)
def left(s): return sum(x["n"] * x["V"] / s[x["name"]] for x in L) / sum(x["n"] * x["V"] for x in L), sum(x["n"] / s[x["name"]] for x in L) / sum(x["n"] for x in L)
def best(C, want):
    lo, hi, r = -14.0, 3.0, None
    for _ in range(90):  # the largest multiplier whose choice stays within the wanted loss
        mid = (lo + hi) / 2; s = {x["name"]: min((lam(x, m) + 10 ** mid * C[x["name"], m], m) for m in ok[x["name"]])[1] for x in L}
        if loss(s) <= want: lo, r = mid, s
        else: hi = mid
    return r
if __name__ == "__main__":
    want = a.loss or loss(u); print(f"proxy {a.proxy}, predicted loss wanted {want:.4f} (1:4 everywhere {loss(u):.4f}); layers without all ratios: {[(k[7:-7], v) for k, v in ok.items() if len(v) < len(ms)]}")
    print("order:", " ".join(x["name"][12:-7] for x in L)); print(f"{'pruned against':16s} {'1:M of every layer':46s} {'loss':>7s} {'at 500':>7s} {'at 12k':>7s} {'mult':>6s} {'weights':>7s}")
    for b, C in B.items():
        s = best(C, want); l = left(s); print(f"{b:16s} {'-'.join(str(s[x['name']]) for x in L):46s} {loss(s):7.4f} {cost(500, s) / cost(500, u):7.3f} {cost(12000, s) / cost(12000, u):7.3f} {l[0]:6.3f} {l[1]:7.3f}")
    for m in (2, 8, 16):
        s = {x["name"]: m if m in ok[x["name"]] else m // 2 for x in L}
        if all(s[k] in v for k, v in ok.items()): l = left(s); print(f"{'1:%d everywhere' % m:16s} {'':46s} {loss(s):7.4f} {cost(500, s) / cost(500, u):7.3f} {cost(12000, s) / cost(12000, u):7.3f} {l[0]:6.3f} {l[1]:7.3f}")
