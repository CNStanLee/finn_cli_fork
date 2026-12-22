"""All measured N:M, dense and mixed designs: depth x width of every weight memory, estimated RAMB18 and placed RAMB18 of the design."""
import glob, json, math, os
from qonnx.core.modelwrapper import ModelWrapper
from finn.util.basic import getHWCustomOp
B = "/mnt/data6/finn_plus_work/"
pats = ["ablation/modesel/*", "ablation/x17/real_*", "ablation/x17/segment@*", "ablation/x24/real_*", "ablation/x25/real_*", "ablation/x9/*", "ablation/timing/*/*", "paper_builds/r18_*"]
for pat in pats:
    for d in sorted(glob.glob(B + pat)):
        j = d + "/output/report/ooc_synth_and_timing.json"
        if not os.path.exists(j):
            continue
        o = json.load(open(j))
        ms = [d + "/output/intermediate_models/" + s for s in ("step_generate_hardware.onnx", "step_create_stitched_ip.onnx", "step_hw_ipgen.onnx", "step_minimize_bit_width.onnx")]
        m = next((x for x in ms if os.path.exists(x)), None)
        if m is None:
            print(d[len(B):], "no model"); continue
        m = ModelWrapper(m)
        mem, est, new, add = [], 0, 0, 0
        for n in m.graph.node:
            if not n.op_type.startswith("MVAU"):
                continue
            i = getHWCustomOp(n)
            if i.get_nodeattr("mem_mode") != "internal_decoupled" or (hasattr(i, "_is_da_mode") and i._is_da_mode()):
                continue
            dep, w = i._weight_memory_shape()
            b = i.bram_estimation("xczu7ev")
            est += b
            lutram = i.ram_style == "auto" and dep <= 64
            new += 0 if lutram else b
            add += w * math.ceil(dep / 64) if lutram else 0
            mem.append(f"{dep:.0f}x{w}{'' if i.ram_style == 'auto' else i.ram_style}:{b}")
        print(f"{d[len(B):]:52s} placed B18 {2 * o['BRAM_36K'] + o['BRAM_18K']:5.0f} LUT {o['LUT']:7.0f} | est {est:5.0f}  <=64 as LUTRAM {new:5.0f} (+{add} bits) | {' '.join(mem[:22])}")
