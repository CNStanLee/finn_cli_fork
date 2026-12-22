"""2026-12-18: placed / estimated LUT per layer of the placed small designs, grouped by execution form.
Reads ablation/calib/<design>.rpt (report_utilization -hierarchical -hierarchical_depth 3 of the routed checkpoint) and the design's
estimate_layer_resources.json, lane_nm_report.json.  usage: python3 calib.py [min_layer_luts]"""
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

A = "/mnt/data6/finn_plus_work/ablation/"
C = A + "calib/"
MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ROW = re.compile(r"\|(\s*)(\S+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")


def placed(path):
    nodes, mem = {}, defaultdict(int)
    parent = None
    for line in open(path):
        m = ROW.match(line)
        if not m:
            continue
        depth = len(m.group(1)) // 2
        inst = m.group(2)
        lut, logic, lutram, srl, ff, b36, b18, uram, dsp = (int(m.group(i)) for i in range(4, 13))
        if depth == 2:
            nodes[inst] = dict(LUT=lut, logic=logic, mem=lutram + srl, FF=ff, B18=2 * b36 + b18, URAM=uram, DSP=dsp)
            parent = inst
        elif depth == 3 and parent and inst.endswith("_wstrm"):
            mem[parent] += lut
    for n in nodes:
        nodes[n]["wstrm"] = mem.get(n, 0)
    return nodes


def form(name, lane):
    if name.startswith("Fused"):
        return "fused adder graph"
    if name.startswith("MVAU_hls"):
        return "MVAU HLS"
    if name.startswith("MVAU_rtl"):
        x = lane.get(name)
        if x is None:
            return "MVAU rtl (no lane report)"
        if x.get("weight_format") != "sfcsr":
            return "MVAU rtl dense"
        if x.get("reorder"):
            return "SF-CSR lane N:M reordered"
        if x.get("pattern"):
            return "SF-CSR lane N:M"
        return "SF-CSR no pattern"
    if name.startswith("Thresholding"):
        return "thresholds"
    if name.startswith("StreamingFIFO"):
        return "FIFO"
    return "other"


g = defaultdict(list)
n_designs = 0
for rpt in sorted(glob.glob(C + "*.rpt")):
    if os.path.getsize(rpt) == 0:
        continue
    key = os.path.basename(rpt)[:-4]
    exp, rest = key.split("_", 1)
    d = A + exp + "/" + re.sub(r"_(\d+)$", r"@\1", rest)
    r = d + "/output/report/"
    try:
        est = json.load(open(r + "estimate_layer_resources.json"))
    except OSError:
        continue
    lane = json.load(open(r + "lane_nm_report.json")) if os.path.exists(r + "lane_nm_report.json") else {}
    p = placed(rpt)
    n_designs += 1
    for n, e in est.items():
        if n == "total" or n not in p:
            continue
        f = form(n, lane)
        if f in ("FIFO", "other", "thresholds"):
            continue
        el = e.get("LUT", 0)
        pl = p[n]["LUT"]
        if el < MIN and pl < MIN:
            continue
        g[f].append((pl / el if el else float("inf"), pl, el, p[n]["wstrm"], key[:-0 or None], n))
print(f"{n_designs} designs, layers with at least {MIN} LUT placed or estimated")
for f, v in sorted(g.items()):
    r = sorted(x[0] for x in v if x[2])
    q = statistics.quantiles(r, n=4) if len(r) >= 4 else r
    print(f"{f:28s} n {len(v):3d}  placed/est: sum {sum(x[1] for x in v) / max(1, sum(x[2] for x in v)):.2f}  median {statistics.median(r):.2f}"
          f"  quartiles {q[0]:.2f}-{q[-1]:.2f}  min {r[0]:.2f} max {r[-1]:.2f}  weight stream {sum(x[3] for x in v) / max(1, sum(x[1] for x in v)):.0%} of placed")
if "-v" in sys.argv:
    for f, v in sorted(g.items()):
        for x in sorted(v):
            print(f"   {f:26s} {x[0]:.2f} placed {x[1]:6d} est {x[2]:7.0f} wstrm {x[3]:5d} {x[4]} {x[5]}")
