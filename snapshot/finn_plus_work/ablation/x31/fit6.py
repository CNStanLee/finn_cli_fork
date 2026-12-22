"""Fused LUT model with comparators (constant operand, only the top bit used) as a class of their own."""
import glob, json, os, re
import numpy as np
from scipy.optimize import lsq_linear
src = open("/mnt/data6/finn_plus_work/ablation/x31/fusedfit.py").read().split("rows = json.load")[0]
exec(src)
P = B + "ablation/x31/fit6b.json"


def classes(whole):
    out = dict(bin={}, ter={}, cmp={}, const={})
    for text in whole.split("endmodule"):
        one_module(text, out)
    return out


def one_module(text, out):
    uses = {}
    for m in re.finditer(r"\bv(\d+)(\[\d+(?::\d+)?\])?", text):
        uses.setdefault(m.group(1), []).append(m.group(2))
    for m in re.finditer(r"wire \[(\d+):0\] v(\d+); \w+_da_core_(shift_adder|ternary_adder) #\(([^)]*)\) op_\d+ \((.*?)\);", text):
        name, kind, p, args = m.group(2), m.group(3), [int(x) for x in m.group(4).split(",")], m.group(5)
        if kind == "ternary_adder":
            w = max(1, p[12] - sorted([p[3], p[7], p[11]])[1])
            c = "ter"
        else:
            sh, o = p[6], p[4]
            w = max(0, min(max(p[0] + max(-sh, 0), p[1] + max(sh, 0)) - abs(sh), o))
            c = "bin"
            if re.search(r",\s*\d+'b", args):
                c = "const"
                rest = list(uses[name])
                for full in (f"[{o - 1}:0]",):
                    if full in rest:
                        rest.remove(full)  # its own output port
                if rest and all(u in (f"[{o - 1}]", f"[{o - 1}:{o - 1}]") for u in rest if u is not None):
                    c = "cmp"
        out[c][w] = out[c].get(w, 0) + 1
    return out


if os.path.exists(P):
    D = json.load(open(P))
else:
    D = json.load(open(B + "ablation/x31/fit4.json"))
    for d in D:
        n = d["name"]
        if d["fam"].startswith("hgq"):
            t = verilog(B + ("hgq/x25/" if n in ("f7597_5.0", "f7620_5.0") else "hgq/x24/") + n + "/tmp.tar.zst", "FusedLayers_rtl_0")
        elif n.startswith("u4_a4"):
            t = verilog(B + "ablation/x24/real_segment_u4_a4_s95_i7@2000000/FINN_TMP.tar.zst", "FusedLayers_rtl_0")
        elif n.startswith("UNSW"):
            t = verilog(B + "ablation/x25/real_segment_UNSW_1of4@2000000/FINN_TMP.tar.zst", "FusedLayers_rtl_0")
        elif n.startswith("r18"):
            t = verilog(B + "paper_builds/r18_hybrid_8k/FINN_TMP.tar.zst", "FusedLayers_rtl_" + n[-1])
        else:
            t = verilog(B + f"ladder/x24/{n}/p5.0_c5.0_nf/tmp.tar.zst", "FusedLayers_rtl_0")
        d["c"] = classes(t)
        if n in ("UNSW_1of4 *", "r18/0"):
            i = t.find("'b")
            print(n, t[max(0, i - 200):i + 300].replace("\n", " | "))
    json.dump(D, open(P, "w"))
y = np.array([d["lut"] for d in D], float)
fam = np.array([d["fam"] for d in D])
weight = np.array([1 / np.sqrt(sum(f == fam)) for f in fam])
b = lambda h, lo=0, hi=99: sum(int(k) * v for k, v in h.items() if lo <= int(k) < hi)
for d in D:
    c = d["c"]
    print(f"{d['name']:18s} LUT {d['lut']:6d} bin {b(c['bin']):6d} const {b(c['const']):5d} n {sum(c['const'].values()):4d} cmp {b(c['cmp']):5d} n {sum(c['cmp'].values()):4d} ter {b(c['ter']):6d}")


def run(name, cols, lo, hi):
    A = np.array([cols(d["c"]) for d in D], float)
    W = (weight / y)[:, None]
    c = lsq_linear(A * W, y * W[:, 0], (lo, hi)).x
    err = A @ c / y
    loo = np.empty(len(D))
    for f in set(fam):
        k = fam != f
        loo[~k] = (A @ lsq_linear(A[k] * W[k], y[k] * W[k, 0], (lo, hi)).x / y)[~k]
    by = " ".join(f"{f} {err[fam == f].min():.2f}-{err[fam == f].max():.2f}" for f in sorted(set(fam)))
    print(f"{name:34s} {np.round(c, 2)} fit {err.min():.2f}..{err.max():.2f} out {loo.min():.2f}..{loo.max():.2f} rms {np.sqrt(np.mean((loo - 1) ** 2)):.3f} | {by}")


e = 1e-6
add = lambda c: {k: c["bin"].get(k, 0) + c["const"].get(k, 0) for k in set(c["bin"]) | set(c["const"])}
for q in (0.2, 0.35, 0.5):
    run(f"bin .5/1, cmp {q}, ter<=3, ter>3", lambda c: [b(add(c), 0, 6), b(add(c), 6, 99), b(c["cmp"]), b(c["ter"], 0, 4), b(c["ter"], 4, 99)], [.5 - e, 1 - e, q - e, 0, 0], [.5 + e, 1 + e, q + e, 9, 9])
run("bin .5/1, cmp free, ter<=3 .7, ter>3", lambda c: [b(add(c), 0, 6), b(add(c), 6, 99), b(c["cmp"]), b(c["ter"], 0, 4), b(c["ter"], 4, 99)], [.5 - e, 1 - e, 0, .7 - e, 0], [.5 + e, 1 + e, 9, .7 + e, 9])
