"""Mean and standard deviation over the seeds of grid.sh (test accuracy after the last epoch), and paired differences between the patterns."""
import glob, json, math, statistics as s
R = "/mnt/data6/finn_plus_work/accuracy/pattern_unsw/runs/"
def g(a, p, w):
    r = {}
    for i in range(10):
        for q in glob.glob(f"{R}{a}_{'1of1' if a == 'dense' else p}_regrow_w{w}_s{i}.json"): r[i] = json.load(open(q))["test"]
    return r
for w in ("0.003", "0.0003"):
    x = g("dense", "", w); print(f"rate {w}: dense {s.mean(x.values()):.2f} +- {s.stdev(x.values()):.2f} (n={len(x)})")
    for p in ("1of4", "2of4", "2of8", "1of8"):
        v = {a: g(a, p, w) for a in ("lane", "adj", "unstr")}; o = [f"{a} {s.mean(y.values()):.2f} +- {s.stdev(y.values()):.2f}" for a, y in v.items()]
        for a, b in (("lane", "adj"), ("lane", "unstr"), ("lane", "dense")):
            y = x if b == "dense" else v[b]; z = [v[a][i] - y[i] for i in v[a] if i in y]
            o.append(f"{a}-{b} {s.mean(z):+.2f} (t {s.mean(z) / (s.stdev(z) / math.sqrt(len(z))):+.1f})")
        print(f"  {p} n={len(v['lane'])}", " | ".join(o))
