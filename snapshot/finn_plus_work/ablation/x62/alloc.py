# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): ratio 1:M per layer for a throughput target, min sum_l S_l(M_l) + lambda * C_l(M_l; T), with the sensitivities of sens.json and the estimated cost of every layer
(LUT equivalents, estimates of ablation/x55/sweep with one ratio everywhere).  The layers are independent, so a multiplier lambda decides every layer on its own.  usage: alloc.py [M ...]"""
import json, os, sys
X = "/mnt/data6/finn_plus_work/ablation/x55/sweep/"; L = json.load(open("/mnt/data6/finn_plus_work/ablation/x62/sens.json"))
order = ["layer1.0.conv1", "layer1.0.conv2", "layer1.1.conv1", "layer1.1.conv2", "layer2.0.downsample.0", "layer2.0.conv1", "layer2.0.conv2", "layer2.1.conv1", "layer2.1.conv2", "layer3.0.downsample.0", "layer3.0.conv1", "layer3.0.conv2",
         "layer3.1.conv1", "layer3.1.conv2", "layer4.0.downsample.0", "layer4.0.conv1", "layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"]  # MVAU 1 to 19 in the graph of the accelerator
node = {f"resnet.{n}.weight": i + 1 for i, n in enumerate(order)}
SRC = {1: [("1118", (0, 1, 2)), ("dense", (0, 1, 2, 3))], 2: [("2228", (0, 1, 2)), ("1of2", (0, 1, 2, 3))], 4: [("1of4", (0, 1, 2, 3))], 8: [("1of8", (0, 1, 2, 3))], 16: [("mix16", (3,)), ("1of16", (0, 1, 2, 3))]}
def eq(x): return x.get("LUT", 0) + 288 * x.get("BRAM_18K", 0) + 4608 * x.get("URAM", 0)
def costs(t):
    C = {}
    for m, src in SRC.items():
        for v, stages in src:
            f = f"{X}{v}_{t}/output/report/estimate_layer_resources.json"
            if v == "mix16" and t == 12000: f = "/mnt/data6/finn_plus_work/ablation/x55/r18_mix16_12k/output/report/estimate_layer_resources.json"
            if not os.path.exists(f): continue
            r = dict(enumerate(eq(x) for k, x in json.load(open(f)).items() if isinstance(x, dict) and k.startswith(("MVAU", "Fused", "DA")))); assert len(r) == 21, f  # in the order of the graph
            for x in L:
                if x["stage"] in stages: C.setdefault((x["name"], m), r[node[x["name"]]])
            C.setdefault(("fixed", 0), r[0] + r[20])
    return C
def pick(C, lam, ms): return {x["name"]: min((x["sens"][str(m)] + lam * C[x["name"], m], m) for m in ms if (x["name"], m) in C and str(m) in x["sens"])[1] for x in L}
def score(C, a): return sum(x["sens"][str(a[x["name"]])] for x in L), C["fixed", 0] + sum(C[x["name"], a[x["name"]]] for x in L), sum(x["n"] * x["V"] / a[x["name"]] for x in L) / sum(x["n"] * x["V"] for x in L), sum(x["n"] / a[x["name"]] for x in L) / sum(x["n"] for x in L)
if __name__ == "__main__":
    ms = tuple(map(int, sys.argv[1:])) or (1, 2, 4, 8, 16); TC = {t: costs(t) for t in (500, 12000)}
    for t, C in TC.items(): print(t, "ratios with costs per layer:", {x["name"][7:-7]: [m for m in ms if (x["name"], m) in C] for x in L if [m for m in ms if (x["name"], m) in C] != list(ms)} or "all")
    U = {m: {x["name"]: m if str(m) in x["sens"] else m // 2 for x in L} for m in ms}
    for t, C in TC.items():
        print(f"--- target {t}"); base = score(C, U[4])
        for m in ms:
            try: s = score(C, U[m]); print(f"  1:{m} everywhere: sensitivity {s[0]:.3f} cost {s[1]:9,.0f} ({s[1] / base[1]:.2f}) mult {s[2]:.3f} weights {s[3]:.3f}")
            except KeyError: pass
        seen = set()
        for e in range(-140, -20):
            a = pick(C, 10 ** (e / 20), ms); k = tuple(a.values())
            if k in seen: continue
            seen.add(k); s = score(C, a); o = [score(TC[u], a)[1] / score(TC[u], U[4])[1] if all((x["name"], a[x["name"]]) in TC[u] for x in L) else float("nan") for u in TC]
            if .1 < s[0] < .6: print(f"  lam 1e{e / 20:.2f}: {'-'.join(str(v) for v in a.values())}  sens {s[0]:.3f}  cost {s[1] / base[1]:.3f} (at 500 {o[0]:.2f}, at 12k {o[1]:.2f}) mult {s[2]:.3f} weights {s[3]:.3f}")
