"""Placed LUTs of fused adder graphs against alkaid's cost, and the widths of their adders (from the generated Verilog)."""
import glob, json, os, re, subprocess, sys
import numpy as np
B = "/mnt/data6/finn_plus_work/"
CACHE = B + "ablation/x31/fused_features.json"
num = r"(-?\d+)"


def verilog(tar, node):
    names = subprocess.run(["tar", "-I", "zstd", "-tf", tar], capture_output=True, text=True).stdout.split("\n")
    want = [n for n in names if re.search(rf"code_gen_ipgen_{node}_[^/]*/{node}_da_core(_logic\d+)?\.v$", n) and "dummy" not in n]
    if not want:
        want = [n for n in names if re.search(rf"/{node}_da_core(_logic\d+)?\.v$", n)]
        d = {os.path.dirname(n) for n in want}
        want = [n for n in want if os.path.dirname(n) == sorted(d)[0]] if d else []
    return subprocess.run(["tar", "-I", "zstd", "-xOf", tar, *want], capture_output=True, text=True).stdout if want else ""


def features(text):
    f = dict(bin={}, ter={}, other={}, n2=0, n3=0)
    for m in re.finditer(r"_da_core_([a-z_]+) #\(([^)]*)\) op_", text):
        kind, p = m.group(1), [int(x) for x in m.group(2).split(",")]
        if kind == "shift_adder":
            b0, b1, s0, s1, out, drop, sh, sub = p
            lo0, hi0, lo1, hi1 = 0, b0, sh, sh + b1
            if sh < 0:
                lo0, hi0, lo1, hi1 = -sh, b0 - sh, 0, b1
            w = max(hi0, hi1) - max(lo0, lo1)  # the bits from the first position where both have one
            w = min(w, out)
            f["bin"][w] = f["bin"].get(w, 0) + 1
            f["n2"] += 1
        elif kind == "ternary_adder":
            w = p[-2]
            lows = sorted([p[3], p[7], p[11]])
            w = max(1, w - max(0, lows[1]))
            f["ter"][w] = f["ter"].get(w, 0) + 1
            f["n3"] += 1
        else:
            f["other"][kind] = f["other"].get(kind, 0) + 1
    return f


rows = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
jobs = []
for d in sorted(glob.glob(B + "ladder/x24/*/p*") + glob.glob(B + "ladder/x27/*/p*") + glob.glob(B + "hgq/x24/*_?.0") + glob.glob(B + "hgq/x25/*_?.0*")):
    if os.path.exists(d + "/syn/util_hier.rpt"):
        jobs.append(d)
for d in jobs:
    k = d[len(B):]
    if k in rows:
        continue
    rep = None
    for l in open(d + "/syn/util_hier.rpt"):
        m = re.match(r"\|\s+inst\s+\|\s+FusedLayers_rtl_0 \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+)", l)
        if m:
            rep = [int(x) for x in m.groups()]
    try:
        fl = list(json.load(open(d + "/out/report/fused_layers.json")).values())[0]
    except Exception as x:
        print("no report", k, x); continue
    t = next((x for x in (d + "/tmp.tar.zst", d + "/FINN_TMP.tar.zst") if os.path.exists(x)), None)
    if rep is None or t is None:
        print("skipped", k, rep, t); continue
    f = features(verilog(t, "FusedLayers_rtl_0"))
    rows[k] = dict(lut=rep[0] - rep[3], ff=rep[4], cost=fl["da_cost"], adders=fl["da_adders"], act=fl["act_modes"], **f)
t = B + "paper_builds/r18_hybrid_8k/FINN_TMP.tar.zst"
if os.path.exists(t) and "r18/0" not in rows:
    lut = {0: 25896}
    for l in open(B + "ablation/x29/fused.rpt"):
        m = re.match(r"\|\s+core\s+\|\s+finn_design_FusedLayers_rtl_(\d)_0_\S+ \|\s*(\d+)", l)
        if m:
            lut[int(m.group(1))] = int(m.group(2))
    fl = json.load(open(B + "paper_builds/r18_hybrid_8k/output/report/fused_layers.json"))
    for i in range(4):
        x = fl[f"FusedLayers_rtl_{i}"]
        rows[f"r18/{i}"] = dict(lut=lut[i], ff=0, cost=x["da_cost"], adders=x["da_adders"], act=x["act_modes"], **features(verilog(t, f"FusedLayers_rtl_{i}")))
json.dump(rows, open(CACHE, "w"))


def bins(h, edges):
    h = {int(k): v for k, v in h.items()}
    return [sum(v for k, v in h.items() if a <= k < b) for a, b in edges]


E = [(0, 4), (4, 6), (6, 9), (9, 99)]
print(f"{'design':42s} {'LUT':>6s} {'cost':>8s} ratio | binary by width <4 4-5 6-8 9+ | ternary same | other")
for k, r in rows.items():
    print(f"{k:42s} {r['lut']:6d} {r['cost']:8.0f} {r['lut'] / r['cost']:.2f} | {bins(r['bin'], E)} | {bins(r['ter'], E)} | {r['other']} {r['act'][:1]}")
