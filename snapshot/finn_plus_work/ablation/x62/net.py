# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62: estimated cost of a whole network of ratios per layer against 1:4 everywhere at the same target, and the sum of the costs per layer that alloc.py used.  usage: net.py <variant> <target> <1-2-...>"""
import json, os, sys
from alloc import L, X, costs, eq
def rep(v, t): return {k: x for k, x in json.load(open(f"{X}{v}_{t}/output/report/estimate_layer_resources.json")).items() if isinstance(x, dict)}
def tot(r, pre=("MVAU", "Fused", "DA")):
    q = [x for k, x in r.items() if k.startswith(pre)]; return sum(x.get("LUT", 0) for x in q), sum(x.get("BRAM_18K", 0) for x in q), sum(x.get("URAM", 0) for x in q), sum(x.get("DSP", 0) for x in q), sum(map(eq, q))
v, t, ms = sys.argv[1], int(sys.argv[2]), [int(m) for m in sys.argv[3].split("-")]
a, b, d = tot(rep(v, t)), tot(rep("1of4", t)), tot(rep("dense", t)); C = costs(t); s = C["fixed", 0] + sum(C[x["name"], m] for x, m in zip(L, ms)); u = C["fixed", 0] + sum(C[x["name"], 4] for x in L)
print(f"{v} at {t}: matrix units LUT {a[0]:,.0f} ({a[0] / b[0]:.3f} of 1:4), BRAM {a[1]:,.0f} ({a[1] / b[1]:.3f}), URAM {a[2]}, DSP {a[3]}, LUT eq {a[4]:,.0f} ({a[4] / b[4]:.3f}, sum of layers {s / u:.3f}); 1:4 {b[0]:,.0f} LUT {b[1]:,.0f} BRAM; dense {d[0]:,.0f} LUT {d[1]:,.0f} BRAM {d[2]} URAM")
f = json.load(open(f"{X}{v}_{t}/output/report/auto_folding_config.json")); g = json.load(open(f"{X}1of4_{t}/output/report/auto_folding_config.json"))
print(" folding", " ".join(f"{q['PE']}x{q['SIMD']}" for k, q in f.items() if k.startswith("MVAU"))); print(" 1:4    ", " ".join(f"{q['PE']}x{q['SIMD']}" for k, q in g.items() if k.startswith("MVAU")))
