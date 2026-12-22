# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""What the selection over runs, a rule per layer (matrix with its activation) and all layers folded choose and cost by the model, from the costs of stage_costs63.py"""
import json, sys
inf = float("inf")
for s in ("lane0", "lane1", "lane2"):
    R = json.load(open(f"/mnt/data6/finn_plus_work/ablation/x63/costs/unsw_{s}.json"))
    for T in sorted({r["T"] for r in R}, reverse=True):
        q = [(r["folded"], r["fused"] or inf, r["in_bits"], r["out_bits"]) for r in R if r["T"] == T]; b = [r["bound"] for r in R if r["T"] == T][0]; g, u = greedy(q); o = dp(q); f = sum(x[0] for x in q)
        run = q[1][2] + sum(x[1] for x in q[1:]) + q[3][3]; parts = sum(x[0] for x in q[1:])
        print(f"{s} {200e6 / T:9,.0f} FPS bound {b:5d}  folded {f:6.0f}  layer rule {g:6.0f} {[int(x) for x in u]}  runs {o:6.0f} {[int(r['unrolled']) for r in R if r['T'] == T]}  F {[round(x[0]) for x in q]}  alone as graphs {[round(x[1] + x[2] + x[3]) for x in q]}  last three: folded {parts:.0f}, run {run:.0f}, cheapest alone {sum(min(x[0], x[1] + x[2] + x[3]) for x in q[1:]):.0f}")
