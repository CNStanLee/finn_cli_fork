"""2026-12-18: what drives placed / estimated LUT of the SF-CSR layers.  Same inputs as calib.py.
usage: python3 calib2.py [min_layer_luts]"""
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
        lut = int(m.group(4))
        if depth == 2:
            nodes[inst] = dict(LUT=lut)
            parent = inst
        elif depth == 3 and parent and inst.endswith("_wstrm"):
            mem[parent] += lut
    for n in nodes:
        nodes[n]["wstrm"] = mem.get(n, 0)
    return nodes


def rank(v):
    s = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(s):
        r[i] = k
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


rows = []
for rpt in sorted(glob.glob(C + "*.rpt")):
    if os.path.getsize(rpt) == 0:
        continue
    key = os.path.basename(rpt)[:-4]
    exp, rest = key.split("_", 1)
    r = A + exp + "/" + re.sub(r"_(\d+)$", r"@\1", rest) + "/output/report/"
    try:
        est = json.load(open(r + "estimate_layer_resources.json"))
        lane = json.load(open(r + "lane_nm_report.json"))
    except OSError:
        continue
    p = placed(rpt)
    for n, x in lane.items():
        if n not in p or n not in est or x.get("weight_format") != "sfcsr":
            continue
        el, pl = est[n].get("LUT", 0), p[n]["LUT"]
        if not el or (el < MIN and pl < MIN):
            continue
        f = "reordered" if x.get("reorder") else ("lane N:M" if x.get("pattern") else "no pattern")
        rows.append(dict(form=f, ratio=pl / el, pl=pl, el=el, ws=p[n]["wstrm"] / pl if pl else 0, PE=x["PE"], SIMD=x["SIMD"],
                         par=x["PE"] * x["SIMD"], fill=x.get("fill") or 0, dens=x.get("density") or 0, rows=x["rows"], cols=x["cols"],
                         fold=(x["rows"] // x["PE"]) * (x["cols"] // x["SIMD"]), pat=x.get("pattern"), key=key, node=n))

lm = [z for z in rows if z["form"] == "lane N:M"]
print(f"lane N:M layers: {len(lm)}; Spearman rank correlation of placed/est with:")
for k in ("PE", "SIMD", "par", "fill", "dens", "fold", "el", "ws"):
    print(f"   {k:5s} {spearman([z[k] for z in lm], [z['ratio'] for z in lm]):+.2f}")


def table(label, keyf, data):
    b = defaultdict(list)
    for z in data:
        b[keyf(z)].append(z)
    print(label)
    for k in sorted(b):
        v = b[k]
        print(f"   {str(k):14s} n {len(v):3d}  median {statistics.median(z['ratio'] for z in v):.2f}  sum {sum(z['pl'] for z in v) / sum(z['el'] for z in v):.2f}")


table("lane N:M by PE*SIMD", lambda z: "<=64" if z["par"] <= 64 else "65-256" if z["par"] <= 256 else "257-512" if z["par"] <= 512 else ">512", lm)
table("lane N:M by fill", lambda z: "<0.3" if z["fill"] < 0.3 else "0.3-0.5" if z["fill"] < 0.5 else ">=0.5", lm)
table("lane N:M by pattern", lambda z: z["pat"], lm)
table("lane N:M by est LUT", lambda z: "<1k" if z["el"] < 1000 else "1k-5k" if z["el"] < 5000 else ">=5k", lm)
print("all SF-CSR layers with est >= 5000 LUT:")
for z in sorted(rows, key=lambda z: -z["el"]):
    if z["el"] >= 5000:
        print(f"   {z['form']:10s} {z['ratio']:.2f} pl {z['pl']:6d} est {z['el']:6.0f} PE {z['PE']:3d} SIMD {z['SIMD']:3d} fill {z['fill']:.2f} pat {z['pat']} ws {z['ws']:.0%} {z['key']} {z['node']}")
