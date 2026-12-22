# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""LUTs, block RAMs and LUT equivalents of the matrix units in the estimates of the ratio per stage, with the accuracy of the seeds that are there. usage: sum.py [target ...]"""
import glob
import json
import os
import sys

X = "/mnt/data6/finn_plus_work/ablation/x55/sweep"; P = "/mnt/data6/finn_plus_work/accuracy/pattern"
FIX = {"1of4": [73.44, 73.57, 73.43], "1of8": [71.88]}
for t in sys.argv[1:] or ("500", "8000", "12000"):
    for v in ("1114", "1118", "1248", "2248", "2228", "1of4", "mix8", "mix16", "early8", "1of8"):
        f = f"{X}/{v}_{t}/output/report/estimate_layer_resources.json"
        if v == "mix16" and t == "12000": f = "/mnt/data6/finn_plus_work/ablation/x55/r18_mix16_12k/output/report/estimate_layer_resources.json"
        if not os.path.exists(f): continue
        q = [(x.get("LUT", 0), x.get("BRAM_18K", 0), x.get("URAM", 0), x.get("DSP", 0)) for k, x in json.load(open(f)).items() if isinstance(x, dict) and k.startswith(("MVAU", "Fused", "DA"))]
        l, b, u, d = (sum(x) for x in zip(*q)); a = list(FIX.get(v, []))
        for g in sorted(glob.glob(f"{P}/r18_lane_{v}_s*_ft.onnx.json")):
            j = json.load(open(g)); y = j.get("final_test") or j.get("final") or [e["test"] for e in j["epochs"] if e.get("test")][-1]
            if v != "1of4": a.append(y)
        print(f"{t:>6s} {v:7s} LUT {l:9,.0f} BRAM {b:5.0f} URAM {u:3.0f} DSP {d:4.0f} eq {l + 288 * b + 4608 * u:9,.0f}  accuracy {sum(a) / len(a) if a else float('nan'):6.2f} ({len(a)})  loss {74.34 - sum(a) / len(a) if a else float('nan'):5.2f}")
