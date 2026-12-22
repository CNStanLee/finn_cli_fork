# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X64: the 13 dense units of 2,304 lanes in ResNet-18 at 12,000 frames per second, placed with DSP multipliers (alone) and with LUT multipliers (in the dense design r18_hls_12k) -> compare.json"""
import json, re
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
A = "/mnt/data6/finn_plus_work/"; rpt = {}
for l in open(A + "paper_builds/util_hier/x6/r18_hls_12k.rpt"):
    m = re.match(r"\|\s+(MVAU_\w+_\d+)\s+\|[^|]*\|\s*(\d+)", l)
    if m and m[1] not in rpt: rpt[m[1]] = int(m[2])
import glob, os
p = [f for f in (A + "paper_builds/r18_hls_12k/output/intermediate_models/step_minimize_bit_width.onnx", A + "paper_builds/r18_hls_12k/output/intermediate_models/step_generate_estimate_reports.onnx") if os.path.exists(f)][0]
r, lut, dsp, n = {}, 0, 0, 0
for node in ModelWrapper(p).graph.node:
    if not node.op_type.startswith("MVAU"): continue
    i = getCustomOp(node); g = i.get_nodeattr
    if (g("PE"), g("SIMD")) != (4, 576): continue
    d = json.load(open(f"{A}ablation/x64/mw{g('MW')}_mh{g('MH')}_pe4_simd576_rtl_dsp.json"))["synth"]; n += 1; lut += rpt[node.name]; dsp += d["LUT"]
    r.setdefault(f"{g('MW')}x{g('MH')}", dict(dsp=d["LUT"], blocks=d["DSP"], lut=[]))["lut"].append(rpt[node.name])
for k, v in r.items(): print(k, v, "%+.1f%%" % (100 * (v["dsp"] / (sum(v["lut"]) / len(v["lut"])) - 1)))
print(n, "units, LUTs with LUT multipliers", lut, "with DSP multipliers", dsp, "%+.1f%%" % (100 * (dsp / lut - 1)), "| share of the design", round(lut / 605034, 3)); json.dump(dict(units=r, n=n, lut=lut, dsp=dsp), open(A + "ablation/x64/compare.json", "w"), indent=1)
