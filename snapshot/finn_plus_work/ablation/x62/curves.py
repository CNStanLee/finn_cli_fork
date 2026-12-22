# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): the whole trade-off between the predicted loss and the estimated cost at two targets, for networks pruned against four budgets -> curves.json"""
import json, sys
sys.argv = [sys.argv[0]] + (sys.argv[1:] or ["--proxy", "bn"])
import budgets as b
R = {}
for name, C in b.B.items():
    seen = {}
    for e in range(-1400, 300, 2):
        lam = 10 ** (e / 100); s = {x["name"]: min((b.lam(x, m) + lam * C[x["name"], m], m) for m in b.ok[x["name"]])[1] for x in b.L}
        seen[tuple(s.values())] = s
    R[name] = [dict(ratio="-".join(map(str, k)), loss=b.loss(s), c500=b.cost(500, s) / b.cost(500, b.u), c12k=b.cost(12000, s) / b.cost(12000, b.u), mult=b.left(s)[0], weights=b.left(s)[1]) for k, s in seen.items()]
json.dump(R, open("curves.json", "w"), indent=1)
import numpy as np
print("cost relative to 1:4 everywhere, interpolated at the same predicted loss")
for w in (0.2, 0.3, 0.4, 0.5, 0.6386, 0.8, 1.0, 1.3, 1.6):
    print(f"loss {w:.2f} ", end="")
    for t in ("c500", "c12k"):
        print(f" | {t}: ", end="")
        for n in R:
            p = sorted((q["loss"], q[t]) for q in R[n]); print(f"{n[:4]}{n[-3:] if 'cost' in n else ''} {np.interp(w, [a for a, _ in p], [c for _, c in p]):.3f} ", end="")
    print()
