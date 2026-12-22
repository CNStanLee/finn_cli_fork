"""Fit of the LUTs of fused adder graphs to the bits of their adders, over all families, with leave-one-family-out errors."""
import glob, json, os, re, sys
import numpy as np
from scipy.optimize import nnls
src = open("/mnt/data6/finn_plus_work/ablation/x31/fusedfit.py").read().split("rows = json.load")[0]
exec(src)
P = B + "ablation/x31/fit4.json"
if os.path.exists(P):
    D = json.load(open(P))
else:
    D = []

    def add(fam, name, lut, text, cost=None):
        f = features(text)
        D.append(dict(fam=fam, name=name, lut=lut, cost=cost, bin={int(k): v for k, v in f["bin"].items()}, ter={int(k): v for k, v in f["ter"].items()}, other=f["other"]))

    def syn(d):
        for l in open(d + "/syn/util_hier.rpt"):
            m = re.match(r"\|\s+inst\s+\|\s+FusedLayers_rtl_0 \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+)", l)
            if m:
                return int(m.group(1)) - int(m.group(4))

    for n in ("f7476_5.0", "h7551_5.0", "uc495_2.0", "uf481_5.0", "ug649_2.0", "ug853_5.0", "uh565_2.0"):
        d = B + "hgq/x24/" + n
        add("hgq-jsc" if n[0] in "fh" else "hgq-unsw", n, syn(d), verilog(d + "/tmp.tar.zst", "FusedLayers_rtl_0"))
    for n in ("f7597_5.0", "f7620_5.0"):
        d = B + "hgq/x25/" + n
        add("hgq-jsc", n, syn(d), verilog(d + "/tmp.tar.zst", "FusedLayers_rtl_0"))
    for n in ("L_d1w8g_a4_s90", "u4g_a4_s90_i8", "d2w8_a4_s85_i8", "N_h64_w2a2_s95", "N_h64_w4a3_s95"):
        d = B + f"ladder/x24/{n}/p5.0_c5.0_nf"
        add("jsc" if n[0] != "N" else "unsw", n, syn(d), verilog(d + "/tmp.tar.zst", "FusedLayers_rtl_0"), list(json.load(open(d + "/out/report/fused_layers.json")).values())[0]["da_cost"])
    d = B + "ablation/x24/real_segment_u4_a4_s95_i7@2000000"
    add("jsc", "u4_a4_s95_i7 *", 1568, verilog(d + "/FINN_TMP.tar.zst", "FusedLayers_rtl_0"), 1516)
    d = B + "ablation/x25/real_segment_UNSW_1of4@2000000"
    add("unsw-nm", "UNSW_1of4 *", 3378, verilog(d + "/FINN_TMP.tar.zst", "FusedLayers_rtl_0"), 4746)
    fl = json.load(open(B + "paper_builds/r18_hybrid_8k/output/report/fused_layers.json"))
    for i, l in enumerate((25896, 27128, 24119, 24998)):
        add("r18", f"r18/{i}", l, verilog(B + "paper_builds/r18_hybrid_8k/FINN_TMP.tar.zst", f"FusedLayers_rtl_{i}"), fl[f"FusedLayers_rtl_{i}"]["da_cost"])
    json.dump(D, open(P, "w"))

y = np.array([d["lut"] for d in D], float)
fam = np.array([d["fam"] for d in D])
weight = np.array([1 / np.sqrt(sum(f == fam)) for f in fam])


def bits(h, lo, hi):
    return sum(int(k) * v for k, v in h.items() if lo <= int(k) < hi)


def run(name, cols):
    A = np.array([cols(d) for d in D], float)
    W = (weight / y)[:, None]
    c, _ = nnls(A * W, y * W[:, 0])
    err = A @ c / y
    loo = np.empty(len(D))
    for f in set(fam):
        k = fam != f
        ci, _ = nnls(A[k] * W[k], y[k] * W[k, 0])
        loo[~k] = (A @ ci / y)[~k]
    print(f"{name:34s} coef {np.round(c, 2)} fit {err.min():.2f}..{err.max():.2f} left out {loo.min():.2f}..{loo.max():.2f} rms {np.sqrt(np.mean((loo - 1) ** 2)):.3f}")
    return c, err, loo


n = lambda h, lo=0, hi=99: sum(v for k, v in h.items() if lo <= int(k) < hi)
oth = lambda d: sum(d["other"].values())
run("bits", lambda d: [bits(d["bin"], 0, 99) + bits(d["ter"], 0, 99)])
run("bin, ter", lambda d: [bits(d["bin"], 0, 99), bits(d["ter"], 0, 99)])
run("bin, ter, other", lambda d: [bits(d["bin"], 0, 99), bits(d["ter"], 0, 99), oth(d)])
run("bin<=3, bin>3, ter", lambda d: [bits(d["bin"], 0, 4), bits(d["bin"], 4, 99), bits(d["ter"], 0, 99)])
run("bin, ter<=3, ter>3", lambda d: [bits(d["bin"], 0, 99), bits(d["ter"], 0, 4), bits(d["ter"], 4, 99)])
c, e, l = run("bin<=3, bin>3, ter<=3, ter>3", lambda d: [bits(d["bin"], 0, 4), bits(d["bin"], 4, 99), bits(d["ter"], 0, 4), bits(d["ter"], 4, 99)])
run("bits and counts", lambda d: [bits(d["bin"], 0, 99), n(d["bin"]), bits(d["ter"], 0, 99), n(d["ter"])])
for d, a, b in zip(D, e, l):
    print(f"  {d['fam']:9s} {d['name']:18s} LUT {d['lut']:6d} fit {a:.2f} left out {b:.2f} | alkaid cost {'-' if d['cost'] is None else round(d['cost'] / d['lut'], 2)}")
