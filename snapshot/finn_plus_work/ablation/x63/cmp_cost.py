# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X63: cost by the model of the matrix units whose index window the new search changes.  usage: cmp_cost.py <build dir> ..."""
import logging, os, shutil, sys
from pathlib import Path
from finn.util.settings import initialize_dummy_settings; initialize_dummy_settings()
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import step_target_fps_parallelization
logging.disable(logging.WARNING)
cost = lambda i, part: (lambda r: (round(r["LUT"]), int(r["BRAM_18K"]), int(r["URAM"]), round(r["LUT"] + 288 * r["BRAM_18K"] + 4608 * r["URAM"])))(i.node_res_estimation(part))
for b in sys.argv[1:]:
    y = [p for p in ("build_front.yaml", "build.yaml") if os.path.exists(f"{b}/{p}")][0]; tmp = "/mnt/data6/finn_plus_work/scratch/x63/cmp_cost_out"; os.makedirs(tmp + "/report", exist_ok=True)
    cfg = DataflowBuildConfig.from_yaml(open(f"{b}/{y}").read()); cfg.output_dir = Path(tmp); part = cfg._resolve_fpga_part()
    new = step_target_fps_parallelization(ModelWrapper(f"{b}/output/intermediate_models/step_specialize_layers.onnx"), cfg); old = ModelWrapper(f"{b}/output/intermediate_models/step_target_fps_parallelization.onnx")
    f = lambda m: [n for n in m.graph.node if "MVAU" in n.op_type]; to = tn = 0
    for o, n in zip(f(old), f(new)):
        io, i = getCustomOp(o), getCustomOp(n); co, cn = cost(io, part), cost(i, part); to += co[3]; tn += cn[3]
        a = lambda q, k: q.get_nodeattr(k) if k in q.get_nodeattr_types() else None
        if (a(io, "sfcsr_window"), a(io, "sfcsr_beats")) != (a(i, "sfcsr_window"), a(i, "sfcsr_beats")): print("   ", o.name, "MW", a(i, "MW"), "MH", a(i, "MH"), "PE", a(i, "PE"), "SIMD", a(i, "SIMD"), "window", a(io, "sfcsr_window"), "->", a(i, "sfcsr_window"), "beats", a(io, "sfcsr_beats"), "->", a(i, "sfcsr_beats"), "LUT, BRAM, URAM, LUT eq.", co, "->", cn)
    print(os.path.basename(b), "matrix units, LUT equivalents", to, "->", tn, flush=True)
