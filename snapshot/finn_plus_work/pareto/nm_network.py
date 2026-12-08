"""Network-level resource estimates for lane-direction N:M sparsity.

The dense numbers are the flow's own estimate reports of a build at a throughput target.
The sparse numbers scale every eligible matrix layer (MVAU, 2-4 bit weights) by the ratio
sparse/dense that the flow's estimate functions gave for single layers with lane N:M masks
(/mnt/data6/finn_plus_work/nm/sfcsr: 256x64, 256x256, 1024x256; 2 and 4 bit; 16-16384 cycles
per input vector), looked up by weight width and by the layer's cycles per input vector.
A layer keeps the dense implementation if the sparse one is not cheaper (LUT + 288 per RAMB18).

usage: nm_network.py DIR [DIR...]   (build dirs with output/report and output/intermediate_models)
"""
import sys
import json
import glob
import collections
import numpy as np

VARIANTS = {  # name: (pattern, key of the layer estimate)
    "1:4 现有内核": ("1:4", "sparse"),
    "1:4 短索引": ("1:4", "sparse_short"),
    "1:8 短索引": ("1:8", "sparse_short"),
}


def ratio_tables():
    acc = collections.defaultdict(list)
    for f in glob.glob("/mnt/data6/finn_plus_work/nm/sfcsr/*.jsonl"):
        for line in open(f):
            p = json.loads(line)
            if p["impl"] != "auto" or p["mask"] != "lane":
                continue
            for key in ("sparse", "sparse_short"):
                s = p.get(key)
                if not s:
                    continue
                d = p["dense"]
                acc[(p["wbits"], f"{p['n']}:{p['m']}", key, p["cycles"])].append(
                    (s["lut"] / d["lut"], (s["bram"] + 0.5) / (d["bram"] + 0.5)))
    tab = collections.defaultdict(dict)
    for (w, nm, key, cyc), v in acc.items():
        tab[(w, nm, key)][cyc] = tuple(np.mean(v, axis=0))
    return tab


TAB = ratio_tables()


def ratio(wbits, nm, key, cycles):
    """(LUT ratio, RAMB18 ratio); 3 bit is the mean of 2 and 4 bit; clamped to the sampled cycles."""
    def one(w):
        t = TAB[(w, nm, key)]
        xs = sorted(t)
        lx = np.log2(np.clip(cycles, xs[0], xs[-1]))
        return tuple(float(np.interp(lx, np.log2(xs), [t[x][i] for x in xs])) for i in (0, 1))
    if wbits in (2, 4):
        return one(wbits)
    a, b = one(2), one(4)
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def network(d):
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.core.datatype import DataType
    from qonnx.custom_op.registry import getCustomOp
    rep = json.load(open(f"{d}/output/report/estimate_layer_resources.json"))
    perf = json.load(open(f"{d}/output/report/estimate_network_performance.json"))
    cand = [f"{d}/output/intermediate_models/{n}.onnx" for n in ("step_generate_estimate_reports", "step_minimize_bit_width")]
    model = ModelWrapper(next(c for c in cand if glob.glob(c)))
    layers = {}
    for node in model.graph.node:
        if not node.op_type.startswith("MVAU"):
            continue
        inst = getCustomOp(node)
        mw, mh, pe, simd = (inst.get_nodeattr(a) for a in ("MW", "MH", "PE", "SIMD"))
        w = inst.get_input_datatype(1).bitwidth()
        layers[node.name] = dict(mw=mw, mh=mh, wbits=w, cycles=(mw // simd) * (mh // pe))
    out = dict(fps=perf["estimated_throughput_fps"], variants={})
    tot = collections.Counter()
    for name, v in rep.items():
        if name != "total" and isinstance(v, dict):
            for k in ("LUT", "BRAM_18K", "DSP"):
                tot[k] += v.get(k, 0)
    out["variants"]["稠密"] = dict(LUT=tot["LUT"], B18=tot["BRAM_18K"], DSP=tot["DSP"], switched=0)
    out["mvau"] = dict(LUT=sum(rep[n].get("LUT", 0) for n in layers), B18=sum(rep[n].get("BRAM_18K", 0) for n in layers),
                       DSP=sum(rep[n].get("DSP", 0) for n in layers), n=len(layers))
    for vname, (nm, key) in VARIANTS.items():
        t, sw = collections.Counter(tot), 0
        m = int(nm.split(":")[1])
        for n, L in layers.items():
            r = rep[n]
            if L["wbits"] not in (2, 3, 4) or L["mw"] < 64 or L["mw"] % m or L["cycles"] < 2:
                continue
            rl, rb = ratio(L["wbits"], nm, key, L["cycles"])
            lut, b18 = r.get("LUT", 0) * rl, r.get("BRAM_18K", 0) * rb
            if lut + 288 * b18 < r.get("LUT", 0) + 288 * r.get("BRAM_18K", 0):
                t["LUT"] += lut - r.get("LUT", 0)
                t["BRAM_18K"] += b18 - r.get("BRAM_18K", 0)
                t["DSP"] -= r.get("DSP", 0)  # the sparse core multiplies in LUTs
                sw += 1
        out["variants"][vname] = dict(LUT=round(t["LUT"]), B18=round(t["BRAM_18K"]), DSP=round(t["DSP"]), switched=sw)
    return out


if __name__ == "__main__":
    for w in (2, 4):
        for nm, key in VARIANTS.values():
            print(f"W{w} {nm} {key}: " + "  ".join(f"@{c}: {ratio(w, nm, key, c)[0]:.2f}/{ratio(w, nm, key, c)[1]:.2f}" for c in (32, 256, 1024, 4096, 16384)))
    res = {}
    for d in sys.argv[1:]:
        try:
            res[d] = network(d)
        except Exception as e:  # noqa: BLE001
            print("skip", d, repr(e)[:120])
            continue
        r = res[d]
        print(f"\n{d.split('/')[-1] if '@' in d else '/'.join(d.split('/')[-2:])}: fps {r['fps']:.0f}, matrix layers {r['mvau']}")
        for k, v in r["variants"].items():
            print(f"   {k:10s} LUT {v['LUT']:8.0f}  RAMB18 {v['B18']:6.0f}  DSP {v['DSP']:5.0f}  layers switched {v['switched']}")
    json.dump(res, open("/mnt/data6/finn_plus_work/pareto/nm_network.json", "w"), indent=1, ensure_ascii=False)
