"""2026-12-18: placed / estimated LUT per layer of the placed ResNet-18 builds (paper_builds/util_hier/x6/<build>.rpt, depth 2),
grouped by execution form.  usage: python3 calib3.py [-v build ...]"""
import json
import os
import re
import statistics
import sys
from collections import defaultdict

P = "/mnt/data6/finn_plus_work/paper_builds/"
ROW = re.compile(r"\|(\s*)(\S+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|")
BUILDS = ["r18_hls_6k", "r18_hls_12k", "r18_1of4_8k", "r18_hybrid_8k", "r18_1of4_12k", "r18_hybrid_12k", "r18_reorder_12k"]


def placed(path):
    out = {}
    for line in open(path):
        m = ROW.match(line)
        if m and len(m.group(1)) // 2 == 2:
            out[m.group(2)] = int(m.group(4))
    return out


def form(n, lane):
    if n.startswith("Fused"):
        return "fused adder graph"
    if n.startswith("MVAU_hls"):
        return "MVAU HLS"
    if n.startswith("MVAU_rtl"):
        x = lane.get(n)
        if x is None or x.get("weight_format") != "sfcsr":
            return "MVAU rtl dense"
        if x.get("reorder"):
            return "SF-CSR reordered"
        return "SF-CSR lane N:M" if x.get("pattern") else "SF-CSR no pattern"
    return None


verbose = [b for b in sys.argv[1:] if b != "-v"]
for b in BUILDS:
    rpt = P + "util_hier/x6/" + b + ".rpt"
    r = P + b + "/output/report/"
    if not os.path.exists(rpt) or not os.path.exists(r + "estimate_layer_resources.json"):
        print(b, "missing")
        continue
    est = json.load(open(r + "estimate_layer_resources.json"))
    lane = json.load(open(r + "lane_nm_report.json")) if os.path.exists(r + "lane_nm_report.json") else {}
    p = placed(rpt)
    g = defaultdict(list)
    for n, e in est.items():
        f = form(n, lane)
        if f is None or n not in p or not e.get("LUT"):
            continue
        g[f].append((p[n] / e["LUT"], p[n], e["LUT"], n))
    line = []
    for f, v in sorted(g.items()):
        line.append(f"{f} n{len(v)} sum {sum(x[1] for x in v) / sum(x[2] for x in v):.2f} med {statistics.median(x[0] for x in v):.2f}"
                    f" ({sum(x[1] for x in v) / 1000:.0f}k placed)")
    print(f"{b:15s} " + " | ".join(line))
    if b in verbose:
        for f, v in sorted(g.items()):
            for x in sorted(v, key=lambda x: x[3]):
                ln = lane.get(x[3], {})
                print(f"     {f:18s} {x[3]:14s} {x[0]:.2f} placed {x[1]:7d} est {x[2]:8.0f} PE {ln.get('PE')} SIMD {ln.get('SIMD')}"
                      f" {ln.get('rows')}x{ln.get('cols')} pat {ln.get('pattern')} fill {ln.get('fill') or 0:.2f}")
