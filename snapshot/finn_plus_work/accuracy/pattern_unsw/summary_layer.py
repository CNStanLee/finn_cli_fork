# Copyright (C) 2026, Changhong Li
"""X49: test accuracy of the 1:4 patterns by layer (one_layer.py, grid_layer.sh) next to the whole-network patterns of grid.sh, means over the seeds and paired differences."""
import glob, json, math, statistics as s
B = "/mnt/data6/finn_plus_work/accuracy/pattern_unsw/"
def g(d, a, w):
    r = {}
    for i in range(10):
        for q in glob.glob(f"{B}{d}/{a}_1of4_regrow_w{w}_s{i}.json"): r[i] = json.load(open(q))
    return r
for w in ("0.003", "0.0003"):
    v = {a: g("runs" if a in ("lane", "adj", "unstr") else "runs_layer", a, w) for a in ("lane", "adj", "unstr", "adjfirst", "adjhidden", "adjperm")}
    print("rate", w)
    for a, y in v.items():
        t = [x["test"] for x in y.values()]; vv = [x["val"] for x in y.values()]
        o = [f"{a:10s} n={len(t)} test {s.mean(t):.2f} +- {s.stdev(t):.2f} val {s.mean(vv):.2f}"]
        for b in ("lane", "adj"):
            if a != b:
                z = [y[i]["test"] - v[b][i]["test"] for i in y if i in v[b]]; sd = s.stdev(z)
                o.append(f"minus {b} {s.mean(z):+.2f} (t {s.mean(z) / (sd / math.sqrt(len(z))):+.1f})")
        print("  " + " | ".join(o))
