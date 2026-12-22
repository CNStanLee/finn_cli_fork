import json
import numpy as np
from scipy.optimize import nnls
R = json.load(open("/mnt/data6/finn_plus_work/ablation/x31/fused_features.json"))
g = {}
for k, r in R.items():
    n = k.split("/")[2] if k.startswith("ladder") else k
    g.setdefault(n, []).append(r)
rows = []
for n, rs in g.items():
    r = rs[0]
    b = {int(k): v for k, v in r["bin"].items()}
    t = {int(k): v for k, v in r["ter"].items()}
    bits = lambda h, lo, hi: sum(k * v for k, v in h.items() if lo <= k < hi)
    rows.append((n, np.mean([x["lut"] for x in rs]), r["cost"], bits(b, 0, 99), sum(b.values()), bits(t, 0, 99), sum(t.values()), sum(r["other"].values()), bits(b, 9, 99), sum(v for k, v in b.items() if k >= 9), b, t))
for x in rows:
    print(f"{x[0]:16s} LUT {x[1]:7.0f} cost {x[2]:7.0f} bin bits {x[3]:6d} n {x[4]:5d} | ter bits {x[5]:6d} n {x[6]:5d} | other {x[7]:4d} | bin 9+ bits {x[8]:5d} n {x[9]:4d} | bits sum {x[3] + x[5]:6d}")
print("binary widths r18/0", sorted(rows[-4][10].items()))
print("ternary widths r18/0", sorted(rows[-4][11].items()))
A = np.array([[x[3] - (x[8] if "r18" in x[0] else 0), x[5], x[8] if "r18" in x[0] else 0, x[7]] for x in rows], float)
y = np.array([x[1] for x in rows])
w = 1 / y
c, res = nnls(A * w[:, None], y * w)
print("LUT = %.2f bin bits + %.2f ter bits + %.2f compare bits + %.2f other" % tuple(c))
for x, p in zip(rows, A @ c):
    print(f"  {x[0]:16s} {x[1]:7.0f} fit {p:7.0f} {p / x[1]:.2f}")
