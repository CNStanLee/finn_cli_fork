# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Flow estimates of the RadioML transformer across targets, with the attention nodes, which the flow does not
estimate, added from the measured builds at 97.6k FPS scaled by their parallelism (cycles at 97.6k / cycles)."""
import json
from pathlib import Path

import onnx

D = Path("/mnt/data6/finn_plus_work/pareto/rml/est_sweep")
# measured per attention head at 97.6k FPS (2,048 cycles): LUT, BRAM18, DSP (util_hier/rml_*.rpt)
ATT = {"LUT": 43500 / 3, "BRAM_18K": 144 / 3, "DSP": 30}
# measured / estimated for everything else at 97.6k (matrix units, thresholds; FIFOs and DWCs not estimated)
for v in ("dense", "1of4"):
    print(v)
    for d in sorted(D.glob(f"{v}_*"), key=lambda p: int(p.name.split("_")[1])):
        r = d / "output" / "report"
        if not (r / "estimate_layer_resources.json").exists():
            print(" ", d.name, "missing"); continue
        tot = json.load(open(r / "estimate_layer_resources.json"))["total"]
        cyc = json.load(open(r / "estimate_layer_cycles.json"))
        perf = json.load(open(r / "estimate_network_performance.json"))
        att = {k: c for k, c in cyc.items() if "Attention" in k}
        scale = sum(2048 / c for c in att.values())
        add = {k: ATT[k] * scale for k in ATT}
        m = onnx.load(d / "output" / "intermediate_models" / "step_generate_estimate_reports.onnx")
        fold = [{a.name: onnx.helper.get_attribute_value(a) for a in n.attribute if a.name in ("SeqFold", "EmbFold")}
                for n in m.graph.node if "Attention" in n.op_type][:1]
        print(f"  {d.name:14s} est FPS {perf['estimated_throughput_fps']:9.0f} max_cycles {perf['max_cycles']:5d} "
              f"({perf['max_cycles_node_name']}) LUT {tot['LUT']:7.0f} B18 {tot['BRAM_18K']:5.0f} DSP {tot['DSP']:5.0f} | "
              f"attention cycles {sorted(set(att.values()))} fold {fold} -> +LUT {add['LUT']:6.0f} +B18 {add['BRAM_18K']:4.0f} +DSP {add['DSP']:4.0f}")
