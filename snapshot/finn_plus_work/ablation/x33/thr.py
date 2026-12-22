"""Threshold units: shape, estimate and placed memories of ResNet-18 1:4 at 8k, and what the small N:M designs hold in block RAM besides the weights."""
import glob, json, re
from qonnx.core.modelwrapper import ModelWrapper
from finn.util.basic import getHWCustomOp
B = "/mnt/data6/finn_plus_work/"
placed = {}
for l in open(B + "paper_builds/util_hier/x6/r18_1of4_8k.rpt"):
    if re.match(r"\|\s+Thresholding", l):
        c = [x.strip() for x in l.split("|")[1:-1]]
        placed[c[0]] = (int(c[2]), int(c[4]), 2 * int(c[7]) + int(c[8]))
for path in [B + "paper_builds/r18_1of4_8k"] + [B + f"ablation/x24/real_nm_{n}" for n in ("L_d1w8g_a4_s90@2000000", "d2w8_a4_s85_i8@10000000", "u4_a4_s95_i7@2000000")]:
    m = ModelWrapper(path + "/output/intermediate_models/step_generate_hardware.onnx")
    print("==", path[len(B):])
    for n in m.graph.node:
        if n.op_type.startswith("Thresholding"):
            i = getHWCustomOp(n)
            o = DT = i.get_output_datatype()
            t = m.get_initializer(n.input[1])
            print(f"  {n.name:22s} NumChannels {i.get_nodeattr('NumChannels'):4d} PE {i.get_nodeattr('PE'):3d} out {o.name} thr {t.shape} width {i.get_input_datatype(1).name if len(n.input) > 1 else ''} trigger {i.get_nodeattr('depth_trigger_bram')}/{i.get_nodeattr('depth_trigger_uram')} est B18 {i.bram_estimation('xczu7ev')} LUT {i.lut_estimation('xczu7ev')} | placed {placed.get(n.name) if 'r18' in path else ''}")
