# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): as excess.py, but at one sum of losses only, that of 1:4 everywhere, which is a network that exists -> excess_at4.json.
Networks pruned against the weights, the operations and the price at the target; their cost at this sum is interpolated between neighbouring networks of the front. Also the plain variant without interpolation: the network of each front that costs least at no larger a sum."""
import json
import numpy as np
import excess as E  # prints and writes excess.json again, with the same numbers
from alloc import L, costs
R = {}
for t in E.T:
    TC = costs(t); ok = {x["name"]: [m for m in E.MS if (m == 1 or str(m) in E.Q[x["name"]]) and (x["name"], m) in TC] for x in L}
    B = {"weights": {(x["name"], m): x["n"] / m for x in L for m in ok[x["name"]]}, "operations": {(x["name"], m): x["n"] * x["V"] / m for x in L for m in ok[x["name"]]}, "price": TC}
    s4 = sum(E.lam(x, 4) for x in L); c4 = TC["fixed", 0] + sum(TC[x["name"], 4] for x in L); Y, Z = {"one ratio": c4}, {"one ratio": c4}
    for n, C in B.items():
        p, net = E.curve(C, TC, ok); Y[n] = float(np.interp(s4, [a for a, _ in p], [c for _, c in p])); Z[n] = min(c for a, c in p if a <= s4 + 1e-9)
        if n == "price": best = min((c, a, s) for s, (a, c) in net.items() if a <= s4 + 1e-9)
    R[t] = {n: dict(interp=y / Y["price"] - 1, plain=Z[n] / Z["price"] - 1) for n, y in Y.items()}
    print(f"{t:6d} FPS sum of 1:4 {s4:.3f}  " + "   ".join(f"{n} {100 * q['interp']:5.1f}% (plain {100 * q['plain']:.1f})" for n, q in R[t].items() if n != "price"), f"  price network {'-'.join(map(str, best[2]))} sum {best[1]:.3f}, {100 * (1 - best[0] / c4):.1f}% less than 1:4")
json.dump(R, open("excess_at4.json", "w"), indent=1)
T = sorted(R); d = [R[t]["weights"]["interp"] - R[t]["operations"]["interp"] for t in T]
for a, b, x, y in zip(T, T[1:], d, d[1:]):
    if x < 0 <= y: print("the two budgets cost the same at about %.0f FPS" % float(np.exp(np.interp(0, [x, y], np.log([a, b])))))
