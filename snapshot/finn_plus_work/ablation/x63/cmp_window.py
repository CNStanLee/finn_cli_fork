# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X63w (2026-12-22): the designs the search selects when it compares the costs of the index windows (window/est_*) against those it selected with the window of the fewest bits (est_*)."""
import json, os, sys
sys.path.insert(0, "/mnt/data6/finn_plus_work/ablation/x63")
from cmp63 import cfg, lane, tot, short, placed, A
def rep(d):
    p = d + "/output/report/lane_nm_report.json"
    return {k: v for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
for t in (100000, 500000, 1000000, 2000000, 5000000):
    for m in ("nm", "single", "segment"):
        for s in ("lane0", "lane1", "lane2"):
            a, b = (f"{A}x63/{w}est_{m}_{s}@{t}" for w in ("", "window/"))
            ca, cb = cfg(a), cfg(b)
            print(f"{t:8d} {m:8s} {s} {'same     ' if ca == cb else 'DIFFERENT'} {tot(a)} -> {tot(b)}  {short(ca)}  ->  {short(cb)}")
