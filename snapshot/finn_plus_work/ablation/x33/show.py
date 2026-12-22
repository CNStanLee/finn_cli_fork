"""Estimates of X30 next to the earlier ones."""
import json, os, re
A = "/mnt/data6/finn_plus_work/ablation/"
def read(d):
    try:
        e = json.load(open(d + "/output/report/estimate_layer_resources.json")); t = e["total"]
        p = json.load(open(d + "/output/report/estimate_network_performance.json"))
    except Exception:
        return None
    f = []
    try: f = [len(v["fused_nodes"]) for v in json.load(open(d + "/output/report/fused_layers.json")).values()]
    except Exception: pass
    return t["LUT"], t["BRAM_18K"], t["DSP"], t["LUT"] + 288 * t["BRAM_18K"] + 4608 * t.get("URAM", 0), round(p["estimated_throughput_fps"]), f or [1 for k in e if "Fused" in k]
for l in open(A + "x33/r18.txt").read().split() + open(A + "x33/est.txt").read().split():
    n = os.path.basename(l); r = read(l)
    if r is None: continue
    m, net, f = re.match(r"est_(\w+?)_(.*)@(\d+)", n).groups()
    old = [A + f"x17/est_{m}@{f}", A + f"x25/{n}", A + f"x24/{n}", A + f"x21/{n}", A + f"x25/est_r18@{f}", A + f"x28/{m}@{f}"]
    if net != "UNSW_1of4": old = old[1:]
    if m == "nm" and net == "r18": old = old[-1:]
    if net != "r18": old = old[:-2]
    o = next((read(x) for x in (old if m == "nm" or net != "UNSW_1of4" else old[1:]) if read(x)), None)
    s = lambda r: "-" if r is None else f"LUT {r[0]:8.0f} B18 {r[1]:5.0f} DSP {r[2]:3.0f} eq {r[3]:8.0f} fused {r[5]}"
    print(f"{net:16s} {m:8s} {int(f):9d} | {s(r)} fps {r[4]} | before {s(o)}")
