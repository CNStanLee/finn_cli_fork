"""Per matrix node of the two 8k FPS ResNet-18 builds: weight memory shape, estimated and placed block RAM and LUTs."""
import json, os, re, sys
from qonnx.core.modelwrapper import ModelWrapper
from finn.util.basic import getHWCustomOp
B = "/mnt/data6/finn_plus_work/paper_builds/"


def report(path):
    out = {}
    for line in open(path):
        c = [x for x in line.rstrip("\n").split("|")[1:-1]]
        if len(c) < 10 or not c[2].strip().isdigit():
            continue
        depth = (len(c[0]) - len(c[0].lstrip()) - 1) // 2
        v = [int(x) for x in c[2:]]  # total LUT, logic, LUTRAM, SRL, FF, RAMB36, RAMB18, URAM, DSP
        if depth == 2:
            out[c[0].strip()] = dict(lut=v[0], lutram=v[2], srl=v[3], ff=v[4], b18=2 * v[5] + v[6], uram=v[7], dsp=v[8])
        elif depth == 1:
            out["total"] = dict(lut=v[0], lutram=v[2], srl=v[3], ff=v[4], b18=2 * v[5] + v[6], uram=v[7], dsp=v[8])
    return out


for name in sys.argv[1:]:
    rpt = report(B + f"util_hier/x6/{name}.rpt")
    est = json.load(open(B + f"{name}/output/report/estimate_layer_resources.json"))
    m = ModelWrapper(B + f"{name}/output/intermediate_models/step_generate_hardware.onnx")
    print("==", name, rpt.get("total"), {k: round(v) for k, v in est["total"].items()})
    groups = {}
    for k, v in rpt.items():
        if k == "total":
            continue
        g = re.sub(r"(_rtl|_hls)?_\d+.*$", "", k)
        a = groups.setdefault(g, dict.fromkeys(v, 0))
        for x in v:
            a[x] += v[x]
    for g, a in sorted(groups.items(), key=lambda t: -t[1]["lut"]):
        e = [v for k, v in est.items() if isinstance(v, dict) and re.sub(r"(_rtl|_hls)?_\d+.*$", "", k) == g]
        print(f"  {g:32s} placed LUT {a['lut']:7d} (LUTRAM {a['lutram']:6d}) B18 {a['b18']:5d} URAM {a['uram']:3d} | estimate LUT {sum(x.get('LUT', 0) for x in e):9.0f} B18 {sum(x.get('BRAM_18K', 0) for x in e):6.0f}")
    print("  node                MW   MH  SIMD  PE  depth  width kbit | est LUT  B18 | placed LUT LUTRAM  B18 URAM")
    for n in m.graph.node:
        if not (n.op_type.startswith("MVAU") or n.op_type.startswith("Fused")):
            continue
        i = getHWCustomOp(n)
        r, e = rpt.get(n.name, {}), est.get(n.name, {})
        if n.op_type.startswith("MVAU"):
            try:
                d, w = i._weight_memory_shape()
            except Exception as x:
                d, w = -1, -1
            s = f"{i.get_nodeattr('MW'):5d} {i.get_nodeattr('MH'):4d} {i.get_nodeattr('SIMD'):5d} {i.get_nodeattr('PE'):3d} {d:6.0f} {w:6.0f} {d * w / 1024:4.0f}"
        else:
            s = " " * 38
        print(f"  {n.name:18s} {s} | {e.get('LUT', 0):7.0f} {e.get('BRAM_18K', 0):4.0f} | {r.get('lut', -1):7d} {r.get('lutram', -1):6d} {r.get('b18', -1):4d} {r.get('uram', -1):3d}")
