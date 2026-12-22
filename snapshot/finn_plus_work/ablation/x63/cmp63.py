# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X63 (2026-12-22): what the final code selects for the UNSW-NB15 network (three seeds, five targets, three strategies) against the designs that were placed for Fig. 18(a) and Table 8.
usage: cmp63.py; a design counts as the same if every matrix node has the same form, folding, order of the inputs, window and memory style"""
import json, os
A = "/mnt/data6/finn_plus_work/ablation/"
def cfg(d):
    p = d + "/output/report/auto_folding_config.json"
    if not os.path.exists(p): return None
    q = json.load(open(p)); r = {}
    for k, v in q.items():
        if isinstance(v, dict) and ("PE" in v or "ram_style" in v) and any(s in k for s in ("MVAU", "Fused", "DA")): r[k] = tuple(sorted((a, str(b)) for a, b in v.items()))
    return r
def lane(d):
    p = d + "/output/report/lane_nm_report.json"; return {k: (v["PE"], v["SIMD"], tuple(v.get("reorder", []))) for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
def tot(d):
    p = d + "/output/report/estimate_layer_resources.json"
    if not os.path.exists(p): return None
    t = json.load(open(p))["total"]; return round(t["LUT"]), t.get("BRAM_18K", 0), t.get("URAM", 0)
def placed(d):
    p = d + "/output/report/ooc_synth_and_timing.json"
    if not os.path.exists(p): return None
    q = json.load(open(p)); return q["LUT"], int(q.get("BRAM_18K", 0) + 2 * q.get("BRAM_36K", q.get("BRAM", 0))) , round(q["fmax_mhz"])
short = lambda c: " ".join(f"{k.replace('MVAU_', '')}:{dict(v).get('PE')}x{dict(v).get('SIMD')}{'d' if dict(v).get('ram_style') == 'distributed' else ''}{'r' if dict(v).get('sfcsr_reorder', '[]') not in ('[]', '') else ''}" for k, v in c.items())
if __name__ == "__main__":
    for s in ("lane0", "lane1", "lane2"):
        for t in (100000, 500000, 1000000, 2000000, 5000000):
            for m in ("nm", "single", "segment"):
                n = f"{A}x63/est_{m}_{s}@{t}"; c = cfg(n); src = next((g for g in ("x46", "x35") if os.path.isdir(f"{A}{g}/real_{m}_{s}@{t}")), None); d = f"{A}{src}/real_{m}_{s}@{t}"; o = cfg(d) if src else None
                same = o is not None and lane(d) == lane(n) and [dict(v).get("ram_style") for v in o.values()] == [dict(v).get("ram_style") for v in c.values()] and len(o) == len(c)
                print(f"{s} {t:8d} {m:8s} est {tot(n)}  {short(c)}  | {src} {'same' if same else 'DIFFERENT'} placed {placed(d) if src else None} est then {tot(d) if src else None}  {short(o) if o and not same else ''}")
