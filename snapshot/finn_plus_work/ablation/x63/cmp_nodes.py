# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X63: estimated against placed resources node by node for the UNSW-NB15 designs.  usage: cmp_nodes.py <mode> <seed> <target>"""
import json, os, re, sys
A = "/mnt/data6/finn_plus_work/ablation/"
m, s, t = sys.argv[1:4]
src = next(g for g in ("x63/placed", "x46", "x35") if os.path.exists(f"{A}{g}/real_{m}_{s}@{t}/output/report/ooc_synth_and_timing.json"))
d = f"{A}{src}/real_{m}_{s}@{t}/output/report/"
print(src, sorted(os.listdir(d)))
e = json.load(open(d + "estimate_layer_resources.json")); f = json.load(open(f"{A}x63/window/est_{m}_{s}@{t}/output/report/estimate_layer_resources.json"))
print("placed", json.load(open(d + "ooc_synth_and_timing.json")))
print("estimate then", {k: (round(v.get("LUT", 0)), v.get("BRAM_18K", 0)) for k, v in e.items() if isinstance(v, dict)})
print("estimate now ", {k: (round(v.get("LUT", 0)), v.get("BRAM_18K", 0)) for k, v in f.items() if isinstance(v, dict)})
