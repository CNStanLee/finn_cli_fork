"""LUT, RAMB18 and LUT equivalents (LUT + 288 RAMB18 + 4608 URAM) of X35 per set of weights and mode; which layers the mix fuses."""
import json, statistics as s
X = "/mnt/data6/finn_plus_work/ablation/x35/"
def r(m, n, f):
    d = X + f"est_{m}_{n}@{f}/output/report/"
    e = json.load(open(d + "estimate_layer_resources.json")); t = e["total"]
    fps = json.load(open(d + "estimate_network_performance.json"))["estimated_throughput_fps"]
    try: fu = [len(v["fused_nodes"]) for v in json.load(open(d + "fused_layers.json")).values()]
    except Exception: fu = []
    return t.get("LUT", 0), t.get("BRAM_18K", 0), t.get("LUT", 0) + 288 * t.get("BRAM_18K", 0) + 4608 * t.get("URAM", 0), fu, fps
N = ["old"] + [f"lane{i}" for i in range(10)] + [f"adj{i}" for i in range(3)] + ["dense"] + [f"dense{i}" for i in range(3)]
for f in (2000000, 500000, 100000):
    for n in N:
        v = {m: r(m, n, f) for m in ("segment", "single", "nm")}
        print(f"{f:8d} {n:7s}", " | ".join(f"{m} {a:6.0f}/{b:2.0f} eq {q:6.0f} {fu or ''} {p/1e6:.2f}M" for m, (a, b, q, fu, p) in v.items()), f"| mix/nm {v['segment'][2] / v['nm'][2]:.2f} mix/single {v['segment'][2] / v['single'][2]:.2f}")
