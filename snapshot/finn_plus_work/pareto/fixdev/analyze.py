"""Fixed-device comparison of ResNet-18 (CIFAR-100) on the U55C from estimate-only builds.

The estimates are corrected by the ratio measured/estimated of the post-route builds at
500 FPS (dense RTL and 1:4; 1:8 uses the 1:4 ratio), per resource. A design fits if its
corrected LUTs, RAMB18 and DSPs are within the given share of the device.
"""
import json, glob, re, sys
U55C = {"LUT": 1303680, "BRAM_18K": 4032, "DSP": 9024}
MEAS = {"dense_rtl": {"LUT": 50223, "BRAM_18K": 2815, "DSP": 387}, "1of4": {"LUT": 42517, "BRAM_18K": 1120, "DSP": 15}}
EST500 = {"dense_rtl": "/mnt/data6/finn_plus_work/paper_builds/r18_dense_rtl", "1of4": "/mnt/data6/finn_plus_work/paper_builds/r18_1of4"}

def total(d):
    r = json.load(open(f"{d}/output/report/estimate_layer_resources.json"))
    if "total" in r:
        return r["total"]
    t = {}
    for v in r.values():
        for k, x in v.items():
            if isinstance(x, (int, float)):
                t[k] = t.get(k, 0) + x
    return t

def fps(d):
    return json.load(open(f"{d}/output/report/estimate_network_performance.json"))["estimated_throughput_fps"]

corr = {}
for v, d in EST500.items():
    t = total(d)
    corr[v] = {k: MEAS[v][k] / t[k] for k in U55C}
corr["1of8"] = corr["1of4"]
for v in list(corr):
    corr[v + "/wide"] = corr[v]
    corr[v + "/wide-rtl"] = corr[v]
rows = [("dense_rtl", 500, EST500["dense_rtl"]), ("1of4", 500, EST500["1of4"])]
for d in sorted(glob.glob("/mnt/data6/finn_plus_work/pareto/fixdev/*r18_*_*")):
    m = re.match(r".*/(w_|wr_)?r18_(dense_rtl|1of4|1of8)_(\d+)$", d)
    if m:
        tag = {None: "", "w_": "/wide", "wr_": "/wide-rtl"}[m.group(1)]
        rows.append((m.group(2) + tag, int(m.group(3)), d))
share = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
out = []
for v, target, d in sorted(rows, key=lambda r: (r[0], r[1])):
    try:
        t = total(d); f = fps(d)
    except Exception as e:
        print(v, target, "missing", e); continue
    c = {k: t[k] * corr[v][k] for k in U55C}
    util = {k: c[k] / U55C[k] for k in U55C}
    fits = all(u <= share for u in util.values())
    out.append(dict(variant=v, target=target, fps=round(f), est={k: round(t[k]) for k in U55C}, corrected={k: round(c[k]) for k in U55C},
                    util={k: round(u, 3) for k, u in util.items()}, fits=fits))
    print(f"{v:9s} {target:5d} fps {f:7.0f}  est LUT {t['LUT']:8.0f} BRAM {t['BRAM_18K']:6.0f} DSP {t['DSP']:5.0f}  "
          f"corr LUT {c['LUT']:8.0f} ({util['LUT']:.0%}) BRAM {c['BRAM_18K']:6.0f} ({util['BRAM_18K']:.0%}) DSP {c['DSP']:5.0f} ({util['DSP']:.0%})  {'fits' if fits else 'no'}")
print("correction", {v: {k: round(x, 3) for k, x in c.items()} for v, c in corr.items()})
json.dump(dict(correction=corr, rows=out, share=share), open("/mnt/data6/finn_plus_work/pareto/fixdev/fixdev.json", "w"), indent=1)
