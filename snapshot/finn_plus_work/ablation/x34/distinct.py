"""Leave out designs whose estimate is the same as that of another mode at the same point; same.txt says which."""
import json, os
X = "/mnt/data6/finn_plus_work/ablation/x34/"
seen, keep, same = {}, [], []
for d in open(X + "real_all.txt").read().split():
    n = os.path.basename(d); e = X + n.replace("real_", "est_")
    m, rest = n[5:].split("_", 1)
    sig = open(e + "/output/report/estimate_layer_resources.json").read() + open(e + "/output/report/estimate_layer_cycles.json").read()
    net = rest.split("@")[0]
    if (net, sig) in seen: same.append(f"{n} = {seen[net, sig]}")
    else: seen[net, sig] = n; keep.append(d)
open(X + "real.txt", "w").write("\n".join(keep) + "\n"); open(X + "same.txt", "w").write("\n".join(same) + "\n")
print(len(keep), "designs to build,", len(same), "equal to another one")
