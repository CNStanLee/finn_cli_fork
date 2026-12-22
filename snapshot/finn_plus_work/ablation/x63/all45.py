# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X63 (2026-12-22): cost that the selection compares (estimates of the final code, window/est_*) and placed cost in LUT equivalents (block RAM of 18 Kb = 288 LUTs) of the UNSW-NB15 designs, three seeds, five targets, three strategies -> all45.json
A placed design counts only if its foldings, orders of inputs and forms are those of the final code; a fused network does not depend on the target."""
import json, os, sys
sys.path.insert(0, "/mnt/data6/finn_plus_work/ablation/x63")
from cmp63 import cfg, lane, tot, placed, short, A
R = {}
for t in (100000, 500000, 1000000, 2000000, 5000000):
    for m in ("nm", "single", "segment"):
        for s in ("lane0", "lane1", "lane2"):
            n = f"{A}x63/window/est_{m}_{s}@{t}"; e = tot(n); f = {k: (dict(v).get("PE"), dict(v).get("SIMD")) for k, v in cfg(n).items()}; hit = None
            for g in ("x63/placed", "x46", "x45", "x35"):
                d = f"{A}{g}/real_{m}_{s}@{t}"
                if not placed(d): continue
                o = cfg(d); fo = {k: (dict(v).get("PE"), dict(v).get("SIMD")) for k, v in o.items()}
                if fo == f and lane(d) == lane(n): hit = (g, d); break
            if not hit and m == "segment" and t == 5000000: hit = ("x35", f"{A}x35/real_segment_{s}@2000000")  # all four layers in one graph, also at 2 million with the unit before the reordering
            p = placed(hit[1]) if hit else None
            R[f"{m} {s} {t}"] = dict(est=e, est_eq=e[0] + 288 * e[1] + 4608 * e[2], placed=p, placed_eq=p[0] + 288 * p[1] if p else None, src=hit[0] if hit else None, folding=f)
            q = R[f"{m} {s} {t}"]; print(f"{t:8d} {m:8s} {s} est {q['est_eq']:6.0f} {e[:2]} placed {q['placed_eq']} {p} {q['src']} ratio {q['est_eq'] / q['placed_eq']:.2f}" if p else f"{t:8d} {m:8s} {s} est {q['est_eq']:6.0f} {e[:2]} NOT PLACED YET")
json.dump(R, open(f"{A}x63/all45.json", "w"), indent=1)
