"""Calibration of the LUT estimate of the sparse (SF-CSR) matrix unit: 36 units alone and the N:M layers of two placed ResNet-18 designs."""
import glob, json, re
import numpy as np
from scipy.optimize import nnls
N = "/mnt/data6/finn_plus_work/"
D = []
for f in sorted(glob.glob(N + "nm/x1*/*.json")):
    d = json.load(open(f))
    if not d.get("synth") or not d.get("beats"):
        continue
    s = d["synth"]
    b = 2 * s["BRAM_36K"] + s["BRAM_18K"]
    if b == 0 and d["est"]["BRAM_18K"] > 0:
        continue  # the weights are in LUTs, which this estimate did not know
    D.append(dict(src="alone", name=f.split("nm/")[1][:-5], p=d["pe"], q=d["simd"], w=d["wbits"], a=d["wbits"], rg=d["regroup"], est=d["est"]["LUT"], lut=s["LUT"], beats=d["beats"]))
# ResNet-18: 3 bit, placed
rpt = {}
for l in open(N + "paper_builds/util_hier/x6/r18_1of4_8k.rpt"):
    m = re.match(r"\|\s+(MVAU_rtl_\d+)\s+\|[^|]*\|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+)", l)
    if m:
        rpt[m.group(1)] = [int(x) for x in m.groups()[1:]]
e = json.load(open(N + "paper_builds/r18_1of4_8k/output/report/estimate_layer_resources.json"))
fold = {0: (4, 27), 6: (16, 12), 7: (32, 12), 8: (32, 12), 9: (32, 12), 10: (4, 8), 11: (16, 12), 12: (32, 12), 13: (32, 12), 14: (32, 12), 15: (4, 8), 16: (16, 12), 17: (32, 12), 18: (2, 72), 19: (8, 72)}
seen = set()
for i, (p, q) in fold.items():
    n = f"MVAU_rtl_{i}"
    key = (p, q, round(e[n]["LUT"]))
    if i == 0 or key in seen:
        continue  # the first layer has 8 bit inputs; equal layers count once
    seen.add(key)
    D.append(dict(src="r18", name=n, p=p, q=q, w=3, a=3, rg=0, est=e[n]["LUT"], lut=rpt[n][0], beats=0))
for d in D:
    p, q, w, a = d["p"], d["q"], d["w"], d["a"]
    d["pq"], d["tree"] = p * q, p * (q - 1) * (w + a + 2)
    d["rest"] = d["est"] - d["pq"] * (w * a + 7) - d["tree"]
y = np.array([d["lut"] for d in D], float)
rest = np.array([d["rest"] for d in D], float)
print(len(D), "units; now: estimate / measured", np.round([min(d["est"] / d["lut"] for d in D), max(d["est"] / d["lut"] for d in D)], 2))


def run(name, cols, use_rest=1.0):
    A = np.array([cols(d) for d in D], float)
    t = y - use_rest * rest
    c, *_ = np.linalg.lstsq(A / y[:, None], t / y, rcond=None)
    r = (A @ c + use_rest * rest) / y
    print(f"{name:40s} {np.round(c, 2)} {r.min():.2f}..{r.max():.2f} rms {np.sqrt(np.mean((r - 1) ** 2)):.3f}")
    return c, r


run("per multiplier by width, tree", lambda d: [d["pq"] * (d["w"] == 2), d["pq"] * (d["w"] == 3), d["pq"] * (d["w"] == 4), d["tree"]])
run("alpha w a + beta, tree", lambda d: [d["pq"] * d["w"] * d["a"], d["pq"], d["tree"]])
run("w a, 1, tree, regroup", lambda d: [d["pq"] * d["w"] * d["a"], d["pq"], d["tree"], d["pq"] * d["rg"]])
run("by width, tree, regroup", lambda d: [d["pq"] * (d["w"] == 2), d["pq"] * (d["w"] == 3), d["pq"] * (d["w"] == 4), d["tree"], d["pq"] * d["rg"]])
c, r = run("by width, tree, regroup, rest", lambda d: [d["pq"] * (d["w"] == 2), d["pq"] * (d["w"] == 3), d["pq"] * (d["w"] == 4), d["tree"], d["pq"] * d["rg"], d["rest"]], 0.0)
for d, x in zip(D, r):
    print(f"  {d['name']:36s} p {d['p']:3d} q {d['q']:3d} w{d['w']} rg {d['rg']} LUT {d['lut']:6d} est {d['est'] / d['lut']:.2f} fit {x:.2f} rest {d['rest'] / d['lut']:.2f}")
